# Block 6 — Monitoring, Observability & Reliability (60–90 min)

> **Goal:** Build a deep understanding of what to monitor in an ML system, the unique problem of "the model is wrong but everything looks fine," how to detect drift and degradation when ground-truth labels are delayed, and how to operate ML services with the same rigor as the rest of production engineering.

---

## Why this block matters

Models silently rot. That sentence is the entire reason this block exists.

A regular service breaks loudly: exceptions get thrown, requests return 500s, alarms fire, on-call gets paged. You know it's broken.

A model breaks quietly: it still returns predictions, still meets its latency SLO, still passes all your unit tests. But the predictions are *wrong* in ways that don't surface as errors. Users see worse recommendations. Fraud slips through. Customer support tickets climb. The CEO asks why revenue is down. Three weeks later, someone realizes the model has been degrading the whole time.

Monitoring is what closes the gap between "the system is up" and "the model is doing its job." It's the most underrated discipline in MLOps, and the one that most often separates teams that ship ML successfully from those that don't.

This block also closes the lifecycle loop. Monitoring detects when retraining is needed (Block 5), surfaces data issues that need feature fixes (Block 1), and triggers the alarms that prompt rollback (Blocks 3 and 4). Without it, the loop never closes.

---

## 1. The two layers of monitoring

ML monitoring stacks naturally into two layers. You need both.

### 1.1 System / infrastructure metrics (necessary but not sufficient)

The standard observability stack you'd have for any production service:

- **Latency** — p50, p95, p99, p99.9. Always look at the tail, not the mean.
- **Throughput** — QPS, requests handled per second, tokens/sec for LLMs.
- **Error rate** — HTTP 4xx and 5xx, model load failures, OOMs, kernel panics.
- **Resource utilization** — GPU %, GPU memory, GPU temperature, CPU, RAM, disk, network.
- **Queue depth** — requests waiting to be served. Leading indicator of latency problems before p99 actually rises.
- **Cold-start rate** — how often is a request hitting a fresh container?
- **Saturation** — KV cache fullness for LLMs, batch size at the model layer, connection pool utilization for downstream calls.

These metrics are well-understood and well-tooled — CloudWatch, Prometheus, Datadog, etc. all do this. ML engineers should not skip them.

**Why system metrics alone are insufficient:** they tell you the model is *running*. They tell you nothing about whether the predictions are any good. A model that predicts random numbers will pass every system-level metric.

### 1.2 Model / prediction quality metrics (the hard part)

This is where ML monitoring departs from regular SRE work:

- **Accuracy / business KPI** — when ground-truth labels are available.
- **Prediction drift** — has the distribution of outputs changed?
- **Data / feature drift** — has the distribution of inputs changed?
- **Calibration** — do predicted probabilities match observed frequencies?
- **Fairness** — is performance equal across demographic slices?
- **Per-slice performance** — is the model degrading on a specific cohort (a country, a customer segment, a device type)?

Each of these has subtleties. Together they answer: "is the model still doing its job?"

---

## 2. The drift family

"Drift" is overloaded as a term. Be specific about which kind you mean.

### 2.1 The four kinds of drift

| Type | What changed | Notation | How to detect |
|------|--------------|----------|---------------|
| **Data drift** (a.k.a. covariate shift) | Input distribution | `P(X)` shifts | PSI, KL divergence, KS test, per-feature stats |
| **Concept drift** | Relationship between X and Y | `P(Y\|X)` shifts | Accuracy drops even when inputs look normal |
| **Prediction drift** | Output distribution | `P(Ŷ)` shifts | Compare prediction histograms over time |
| **Label drift** (a.k.a. prior shift) | Base rate of labels | `P(Y)` shifts | Compare label distribution over time |

**Why these matter separately:**

- **Data drift** alone doesn't always hurt. The model may still be right on the new distribution — or it may be wildly wrong. You can't tell without measuring outcomes.
- **Concept drift** always hurts. The world's rules changed. The model still sees familiar inputs but maps them to the wrong outputs.
- **Prediction drift** is a cheap proxy when ground-truth labels are delayed. If predictions look statistically different than before, something is happening — either data drift, concept drift, or both.
- **Label drift** indicates the underlying base rate has changed. Useful for adjusting thresholds even if the model itself is still good.

### 2.2 Detecting data drift in practice

For each feature, compare its distribution in production today to its distribution in the training data (or a recent reference window).

**Categorical features:** Population Stability Index (PSI), chi-squared test.

**Numeric features:** Kolmogorov-Smirnov (KS) test, Wasserstein distance, KL divergence, PSI on binned values.

**Embeddings / high-dimensional:** Maximum Mean Discrepancy (MMD), classifier-based drift detection (train a small classifier to distinguish "training data" from "production data"; if it succeeds, distributions have drifted).

**PSI quick reference** (the most common in industry):
- PSI < 0.1 → no significant shift
- 0.1 ≤ PSI < 0.2 → moderate shift, investigate
- PSI ≥ 0.2 → significant shift, alert

PSI is popular because it's simple, interpretable, and works on both numeric and categorical features after binning.

### 2.3 Detecting prediction drift

Compare today's prediction distribution to a reference window's prediction distribution. Same statistical tools as data drift (PSI, KS).

For **classification**: compare class probability distributions, or compare the rate at which each class is predicted.

For **regression**: compare quantile distributions of predictions.

For **ranking**: compare distribution of scores, or position-level statistics.

Prediction drift is your **best leading indicator** when labels are delayed. The model can't tell you "I'm wrong now" — but it can tell you "I'm predicting differently now," and you investigate from there.

### 2.4 Concept drift — the hardest one

Concept drift means the relationship between X and Y has changed: the world's rules are different now.

You cannot detect concept drift from inputs alone — by definition, inputs may still look normal. You need:

- **Labels** (delayed but eventually arriving) to compute accuracy directly.
- **Proxy outcomes** — business KPIs that arrive faster (CTR, conversion).
- **Explicit feedback** (user reports, dispute rates).
- **A/B tests** comparing current model to a recently retrained one.

Examples of concept drift:
- COVID hit, everyone's purchasing patterns changed — old fraud signals no longer correlate with fraud.
- Search query intent shifts as a new product category becomes popular.
- A regulation change alters what counts as "default" in credit modeling.

The defense against concept drift is **fast retraining cadence** — if the world changes, ship a new model trained on the new world.

### 2.5 Reference windows — the gotcha

All drift detection compares "now" to "a reference." Choosing the reference is harder than it sounds.

- **Training data** as reference — appropriate when checking "is production looking like what we trained on?"
- **Yesterday / last week** as reference — appropriate for catching sudden changes; misses slow drift.
- **Rolling baseline** (e.g., trailing 30-day average) — adapts to gradual shifts; can miss legitimate slow degradation by treating it as the new normal.

A pragmatic setup uses *both* — alarm if today differs from training data AND if today differs from yesterday. Different alarms for different timescales.

---

## 3. The ground-truth-delay problem

In many ML systems, you don't get labels immediately. This is the defining problem of ML monitoring.

### 3.1 The reality

- **Click prediction:** you learn 30 seconds later if the user clicked.
- **Recommendations:** did the user enjoy the content? You see it via watch time, repeat visits — over days.
- **Fraud detection:** chargebacks arrive in 1-90 days.
- **Credit underwriting:** default labels arrive in 6-24 months.
- **Insurance risk:** claims arrive in years.
- **Medical diagnosis:** sometimes you never get a definitive ground truth.

### 3.2 The implication

You cannot measure accuracy in real time. You must rely on **proxies**:

- **Prediction drift** — outputs look different than before.
- **Data drift on input features** — inputs look different.
- **Business KPIs that arrive faster** — CTR, conversion, revenue, engagement.
- **A/B test results** comparing models on real traffic.
- **Shadow comparison** — new model's predictions vs old model's predictions on the same inputs.
- **Calibration on partial labels** — for the fraction of predictions where labels arrive quickly, are the probabilities well-calibrated?

### 3.3 The delayed-label evaluation pipeline

When labels eventually arrive, you join them with the original predictions to compute true accuracy. This is a continuous, asynchronous pipeline:

```
   Predictions logged at time T0 (with model version, features, prediction)
                            │
                            ▼ (eventually)
   Labels arrive at time T0 + delay
                            │
                            ▼
   Daily join job: match labels to predictions
                            │
                            ▼
   Compute model accuracy for prediction cohort from time T0
                            │
                            ▼
   Update evaluation dashboard:
     "Model v17, predictions from May 1-7, accuracy: 0.84"
```

This means **your "current accuracy" dashboard is always reporting a delayed window**. For a 30-day-delay system, today's accuracy number is for predictions made 30+ days ago. Communicate this clearly so consumers don't misinterpret.

### 3.4 Selection bias in delayed labels

A subtle trap: if your model's decisions affect whether labels arrive, you have **selection bias**.

Examples:
- Fraud detection: you block transactions the model flags. You never learn whether those would have been fraud. Your eventual accuracy measurement is only on the *un-blocked* transactions.
- Recommendations: users only watch what you show them. You never learn whether the items you didn't recommend would have been hits.
- Credit underwriting: you only approve loans the model predicts low-risk. You only see defaults among approved loans.

**Mitigations:**
- **Reserve a small random control group** that bypasses the model's filtering. Their labels give you unbiased ground truth on the full distribution.
- **Use counterfactual evaluation methods** (inverse propensity weighting, doubly-robust estimation) to correct for selection bias when a control group isn't feasible.

This bites every production ML team that doesn't plan for it. Ask in interviews — it's a high-signal differentiator.

---

## 4. Online evaluation: A/B tests and shadow traffic

Offline accuracy on a held-out test set is necessary but not sufficient. You ultimately care about whether the model improves the **business metric** in production.

### 4.1 A/B testing

Split live traffic between candidate (treatment) and current (control) models. Measure the business KPI difference.

What to know:

- **The business metric, not model accuracy.** A more accurate model can still lose an A/B test if its accuracy gains don't translate to user behavior, or if it introduces side effects (e.g., recommending only safe content reduces engagement variety).
- **Sample size requirements.** For small effect sizes, you need lots of traffic for statistical power. Plan the experiment duration upfront — running too short produces inconclusive results; running too long delays decisions.
- **Guardrail metrics.** In addition to the primary metric, track guardrails that should not regress (latency, error rate, fairness metrics). A win on the primary metric is invalid if a guardrail breaks.
- **Long-term effects.** Some changes look good in the first week but degrade over time as users adapt. Long-running holdouts (a small % held back from the treatment) help measure this.
- **Network effects.** In two-sided marketplaces (Uber, Airbnb), one user's experience affects another. Cluster randomization may be needed.

### 4.2 Shadow traffic (mirroring)

Run the candidate model in parallel with the production model on the *same* requests, but only return the production model's prediction. Log both.

Why shadow is valuable:
- **Zero user risk** — candidate's mistakes never reach a user.
- **Same inputs, same conditions.** You're comparing the two models on identical traffic.
- **Cheap signal** when ground truth eventually arrives (you can compute accuracy for both on the same labels).

Limitations:
- Doesn't catch issues that only manifest when the candidate's predictions affect user behavior (recommendation feedback loops).
- Doubles compute cost while shadowing.

Shadow → A/B → ramp is the standard rollout sequence.

### 4.3 Interleaving (for ranking systems)

A specialized technique for ranking: each user gets a results list interleaved from both models, with provenance tracked. The model whose items get more clicks wins. More statistically efficient than splitting users.

### 4.4 Holdout populations

A small % of users always get the baseline (or no model at all). They serve as a permanent control for measuring long-term effects of "ML in the loop."

---

## 5. Logging predictions for offline analysis

For every prediction served in production, log enough information to reconstruct what happened. This is the data substrate that makes everything else possible.

### 5.1 What to log

- **Request ID** — correlation key.
- **Timestamp.**
- **Model version + container image digest** (Block 3) — exactly which model made the call.
- **Input features** — or a hash if they contain PII; or a sample for high-volume systems.
- **Preprocessed model input** (the tensor that went into the model) — invaluable for debugging skew.
- **Raw model output** — logits or probabilities, before threshold/post-processing.
- **Final prediction** — what was returned to the caller.
- **Latency breakdown** — feature fetch, preprocess, inference, post-process.
- **Caller / use-case identifier** — to slice by customer or surface.

### 5.2 Where it goes

The volume is large — a production model serving 10K QPS produces 864M prediction records per day. Strategies:

- **Sampled logging** — log all predictions for low-volume requests; sample at, say, 1% for the highest-volume.
- **Tiered storage** — recent logs in hot store (DynamoDB, OpenSearch) for fast investigation; older logs in S3 partitioned by date for batch analysis.
- **Streaming sink** — Kafka / Kinesis → S3 via Firehose or Kafka Connect.
- **Schema discipline** — log with a typed schema so downstream join with labels works without parsing pain.

### 5.3 What this enables

- **Offline replay** against new model candidates — "how would model v18 have scored last week's traffic?"
- **Post-mortem debugging** when something goes wrong — find the exact request, replay it, identify the cause.
- **Joining with labels** when they arrive — compute true accuracy by cohort, model version, slice.
- **Drift computation** — historical data is the reference for "how things looked before."
- **Training data for the next model** — production logs become tomorrow's training set (mind feedback loops).

---

## 6. Alerting — designing it well

Alerts that no one acts on, alerts that fire constantly, alerts whose runbook is "ask Alice" — all are worse than no alerts at all. Design alerts deliberately.

### 6.1 What to alert on

Roughly in order of frequency you'll actually hit them:

1. **Latency p99 over SLO** — the most common page in production ML.
2. **Error rate spike** — model crashes, OOMs, deployment failures.
3. **Prediction drift** — outputs look statistically different than usual.
4. **Feature drift** — input distribution shifted.
5. **Data freshness** — upstream feature pipeline is late or stale.
6. **Training pipeline failure** — automated retraining didn't run or didn't produce a registerable model.
7. **Accuracy drop** — when ground truth catches up.
8. **Cost / throughput anomalies** — sudden spike in GPU usage, cost overruns.
9. **Per-slice regression** — one demographic cohort degrades while overall metrics look fine.

### 6.2 What every alert needs

- **A clear definition** — what is the metric, what is the threshold, on what window?
- **A severity** — is this a page (wake someone up) or a ticket (look at tomorrow)?
- **A runbook** — first steps to investigate. "Page on prediction drift" is useless without "look at these dashboards, check this upstream pipeline, here's the rollback command."
- **An owner** — who is responsible when it fires? (A team, not a person.)
- **A test in the alert pipeline itself** — does the alert actually fire when conditions warrant? Many alerts silently fail because they were misconfigured.

### 6.3 Alert fatigue is the enemy

If your team gets paged 50 times a week, they'll ignore the one critical page. Discipline:

- **Aggregate flappy alerts.** If a metric crosses threshold for 1 minute every hour, that's not 24 incidents per day.
- **Auto-resolve when conditions clear.**
- **Suppress during known maintenance windows.**
- **Review alert volume regularly.** Any alert that fires more than once a week deserves a postmortem on the alert itself — is it too sensitive, is the runbook wrong, is the underlying issue unfixed?

### 6.4 SLOs and error budgets

Borrow the SRE discipline: define explicit Service Level Objectives ("p99 latency < 100ms 99% of the time over 30 days"), accept that you'll occasionally miss them, and burn your **error budget** carefully.

For ML models, you can also define quality SLOs:
- "Model accuracy must remain within 2pp of last week's value."
- "Prediction drift PSI must remain < 0.2 for 95% of monitored features."

When the error budget burns, you stop shipping changes and focus on reliability. This forces the tradeoff between velocity and stability into an explicit conversation.

---

## 7. Common failure modes (interview-bait)

These are the patterns interviewers love to ask "have you seen this?" about. Be able to identify each one cold.

### 7.1 Stale features

The feature pipeline broke or fell behind. The online store has data from 3 days ago. The model serves predictions that look reasonable but are based on stale state.

**Symptom:** predictions look normal; accuracy slowly degrades; freshness monitoring shows the issue.

**Defense:** explicit freshness monitoring on every feature in the online store. Alarm if any feature hasn't updated in N expected intervals.

### 7.2 Training/serving skew

The feature pipeline that produces training data and the feature pipeline (or inline computation) at serving time diverged. Model learns one distribution, serves another.

**Symptom:** offline metrics look great, online metrics are bad, no other obvious explanation.

**Defense:** feature stores with single-definition / dual-materialization (Block 1). Continuous validation that offline-computed and online-computed values agree for the same entity.

### 7.3 Upstream schema change

A column changed type or semantics. The model silently uses garbage. Worst case: the column was renamed and the model is now reading a different feature entirely.

**Symptom:** sudden accuracy drop coincident with an upstream change you didn't know about.

**Defense:** schema enforcement at the storage layer (Iceberg, Delta), schema validation in the feature pipeline, contracts between upstream producers and downstream consumers.

### 7.4 Model staleness

The world drifted but nobody retrained. Often happens when the team that owns the model has moved on or is busy with new work.

**Symptom:** slow accuracy degradation over weeks/months.

**Defense:** explicit "model freshness SLO" — alarm if the production model is older than N days. Continuous training (Block 5) makes this less of an issue.

### 7.5 Feedback loops

The model's own outputs influence future training data. Compounds over time.

Examples:
- Recommender shows item X → user clicks X → model learns "users like X" → recommends more X → eventually only X is recommended.
- Fraud model blocks transactions it flags → no labels for blocked transactions → model never learns its own mistakes.

**Defense:** holdout populations that bypass the model, propensity-weighted training data, explicit injection of exploration (epsilon-greedy, Thompson sampling).

### 7.6 Outlier inputs (out-of-distribution requests)

Production sees inputs the model never saw in training. Behavior is undefined.

**Symptom:** specific users / queries / inputs produce wildly wrong predictions; bulk metrics look fine.

**Defense:** out-of-distribution detection at serving time; fall back to a conservative default for high-uncertainty inputs.

### 7.7 The silent regression

A code change to preprocessing (e.g., a normalization constant) is shipped. Predictions still look numerically normal, but they're now subtly wrong. No alarm fires.

**Symptom:** discovered weeks later when a customer complains.

**Defense:** integration tests that compare end-to-end output on a fixed sample of inputs against a known-good reference; alarm on any drift.

### 7.8 Per-slice degradation

Aggregate metrics look fine because the model still works for the majority cohort, but it has collapsed on a smaller cohort.

**Symptom:** a customer or demographic group complains about quality; aggregate dashboards don't show the issue.

**Defense:** slice-aware monitoring — break down accuracy/drift by every dimension you care about (country, device, customer tier, language, age cohort) and alert on per-slice regressions.

### 7.9 Tokenizer / preprocessor version mismatch (LLM-specific)

The tokenizer used at inference doesn't exactly match the one used at training. The model gets different token IDs than expected. Predictions look superficially normal but quality is degraded.

**Defense:** package the tokenizer with the model artifact (Block 3); test that round-tripping known examples produces expected token IDs.

### 7.10 Cost regression (an underrated failure)

A code change makes inference 2× more expensive without changing accuracy. Latency and accuracy SLOs still hold; the bill suddenly doubles.

**Defense:** cost monitoring with attribution per model version, alerts on cost-per-request anomalies.

---

## 8. Slice-aware monitoring (worth its own section)

Aggregate metrics lie. A model with 95% overall accuracy can have 50% accuracy on Spanish-language inputs while being 99% on English. The overall number is meaningless if 5% of your users are getting half-broken service.

### 8.1 Dimensions to slice on

The right dimensions are use-case specific. Common ones:

- **Geographic** — country, region, city.
- **Demographic** — age cohort, gender (where ethically appropriate and legal), income bracket.
- **Behavioral** — new vs returning user, power vs casual user.
- **Device** — mobile vs desktop, OS, app version.
- **Language / locale.**
- **Customer tier** — free vs paid, enterprise vs SMB.
- **Time** — time of day, day of week, season.
- **Traffic source.**
- **Cohort by entry date.**

### 8.2 What to measure per slice

For each slice, monitor the same metrics as overall:
- Accuracy / KPI.
- Latency.
- Error rate.
- Prediction distribution.
- Drift.

### 8.3 Operational discipline

- **Alert on per-slice regressions**, not just aggregate. A 10pp drop on one slice is worth alerting on even if aggregate is unchanged.
- **Investigate slice differences during model promotion** — don't approve a new model just because aggregate metrics improved; check that every slice you care about is at least non-regressing.
- **Bake slicing into model cards** (Block 3) — document expected performance by slice.

---

## 9. Calibration

A subtle but important monitor: are the model's predicted probabilities **meaningful**?

A well-calibrated model that says "70% chance of fraud" should be right about 70% of the time when it makes that prediction. Many models are accurate but poorly calibrated — they may rank items correctly but report probabilities that are systematically too confident or too uncertain.

### 9.1 Why calibration matters

Many downstream uses of model output rely on the probability being meaningful:

- **Thresholds** — "send to human review if fraud probability > 0.6." This threshold is meaningless if the model isn't calibrated; "0.6" can mean anything.
- **Combining models** — averaging predictions from multiple models assumes their outputs are on the same scale.
- **Expected value calculations** — "expected revenue from showing this ad" requires that the predicted CTR is the actual probability of click.
- **Risk-based decisions** — credit scoring, medical diagnosis.

### 9.2 How to measure

**Reliability diagram (calibration curve).** Bin predictions by probability (e.g., 0-10%, 10-20%, ...). For each bin, plot predicted probability vs actual outcome rate. A perfectly calibrated model lies on the diagonal.

**Expected Calibration Error (ECE).** Single number summarizing how far the calibration curve deviates from the diagonal.

**Brier score.** Mean squared error between predicted probabilities and actual outcomes. Combines calibration and resolution.

### 9.3 How to fix

If calibration drifts, you can recalibrate without retraining:
- **Platt scaling** — fit a logistic regression on top of the model's outputs.
- **Isotonic regression** — non-parametric monotonic transformation.

Both are cheap and can be re-fit on recent data when calibration drifts.

---

## 10. Fairness and responsible-AI monitoring

For models that affect humans, you need to monitor for disparate performance across protected groups. This is a deep area; the brief production-engineering version:

### 10.1 Metrics

- **Demographic parity** — equal positive prediction rates across groups.
- **Equalized odds** — equal true-positive and false-positive rates across groups.
- **Predictive parity** — equal precision across groups.

These can be in tension — you usually can't optimize all simultaneously. Pick the one that matches your fairness goal.

### 10.2 What to monitor

- Per-protected-group accuracy and error rates.
- Per-group calibration.
- Selection rates (who gets approved / rejected / shown a high-cost decision).
- Drift in any of these over time.

### 10.3 Tools

**SageMaker Clarify** generates bias reports tied to specific models in the registry. **Fairlearn** and **AIF360** are open-source alternatives.

For regulated use cases (credit, employment, healthcare), this monitoring is often legally required.

---

## 11. The observability stack — what tools do what

A typical production ML observability stack:

| Need | Common tool |
|------|-------------|
| System metrics | CloudWatch, Prometheus, Datadog |
| Logs (system + prediction) | CloudWatch Logs, Splunk, OpenSearch |
| Distributed tracing | X-Ray, Jaeger, Tempo |
| Metric dashboards | CloudWatch Dashboards, Grafana |
| Model quality monitoring | SageMaker Model Monitor, Arize, WhyLabs, Fiddler, Evidently |
| Drift detection | Same as model quality tools |
| Experiment tracking (for offline eval) | MLflow, W&B, SageMaker Experiments |
| Alerting | PagerDuty, OpsGenie, CloudWatch Alarms |
| Lineage / impact analysis | SageMaker Lineage, OpenLineage, Datakin |

You don't need every tool — but you do need every *capability*. Underinvesting in any layer above creates blind spots.

---

## 12. AWS reference architecture for ML monitoring

A representative AWS-native ML monitoring stack:

```
   Inference endpoint
       │
       ├── system metrics ───────▶ CloudWatch Metrics ──▶ CloudWatch Alarms ──▶ PagerDuty
       │
       ├── logs ─────────────────▶ CloudWatch Logs ──┐
       │                                              │
       ├── traces ───────────────▶ X-Ray              │
       │                                              │
       └── prediction logs ──────▶ Kinesis Firehose ──┴──▶ S3 (Iceberg)
                                                            │
                            ┌───────────────────────────────┼───────────────────────────┐
                            ▼                               ▼                           ▼
                  ┌──────────────────────┐    ┌────────────────────────┐    ┌──────────────────┐
                  │ SageMaker Model      │    │ Daily join job:        │    │ Drift detection  │
                  │ Monitor              │    │ predictions + labels   │    │ pipeline (custom │
                  │                      │    │ → accuracy by cohort   │    │ via SageMaker    │
                  │ - data quality       │    │                        │    │ Processing or    │
                  │ - model quality      │    └────────┬───────────────┘    │ Glue + tools     │
                  │ - bias drift         │             │                    │ like Evidently)  │
                  │ - feature attr drift │             ▼                    └────────┬─────────┘
                  └──────┬───────────────┘    ┌────────────────────────┐             │
                         │                    │ Evaluation dashboard   │             │
                         ▼                    │ (QuickSight, Grafana)  │             ▼
                  ┌──────────────────────┐    └────────────────────────┘    ┌──────────────────┐
                  │ Alarms on drift      │                                  │ Alarms on drift  │
                  │ violations           │                                  │ → EventBridge    │
                  └──────┬───────────────┘                                  │ → trigger        │
                         │                                                  │ retrain pipeline │
                         ▼                                                  └──────────────────┘
                  PagerDuty / Slack
```

Throughout, **SageMaker Clarify** generates fairness/bias reports tied to model versions.

---

## 13. Tradeoffs and decisions you'll be asked about

### Real-time drift detection vs batch drift detection
- **Real-time** (compute drift continuously on a sliding window): low-latency detection; expensive to run; risk of noise from small windows.
- **Batch** (compute drift daily on yesterday's data): cheap; delayed detection by 1 day.
- **Pragmatic default:** batch daily for most features; real-time only for the most critical signals.

### Alert on prediction drift vs accuracy drop
- **Prediction drift:** leading indicator, available immediately, but high false-positive rate (drift doesn't always mean degradation).
- **Accuracy drop:** unambiguous, but delayed by label arrival.
- **Right approach:** alert on both; treat prediction drift as a softer signal that triggers investigation, not necessarily immediate action.

### Per-slice monitoring depth
- **Few slices, many alerts:** noisy; team burns out.
- **Many slices, no alerts:** invisible failures.
- **Right approach:** alert only on slices that materially impact business; track all slices for investigation.

### Synthetic monitoring vs production monitoring
- **Synthetic** (run canary inputs through the model continuously and verify outputs): catches model availability and gross quality regressions; doesn't catch drift.
- **Production** (monitor real traffic): catches drift; misses problems on rare inputs.
- **Right approach:** both. Synthetic catches the "model is broken" cases; production catches the "model is wrong" cases.

### Vendor tooling vs build-your-own
- **Vendor (Arize, WhyLabs, Fiddler):** fast time-to-value; opinionated; pricey at scale.
- **DIY (Evidently + Prometheus + Grafana):** flexible; takes time to build; cheaper.
- **Pragmatic:** start with a vendor for fast value; consider DIY when scale or specific needs justify it.

---

## 14. Common interview questions

### Easier

**1. How do you detect that a model in prod has degraded?**

Three layers of signal:

- **Direct measurement** — when labels arrive, compute accuracy on prediction cohorts. Alert if accuracy drops past a threshold relative to baseline.
- **Proxy signals when labels are delayed** — prediction drift (output distribution shifted), business KPI movements (CTR, conversion, revenue), customer complaints.
- **Upstream indicators** — feature drift, feature freshness, schema changes, training pipeline failures.

In practice you need all three because each catches different failure modes at different latencies. Accuracy drop is the ground truth but slow. Prediction drift is fast but noisy. Upstream indicators are pre-emptive.

**2. What is training/serving skew, and how do you detect it?**

Training/serving skew is when the data the model sees at training time and the data it sees at serving time disagree, even though they're supposed to be identical. The model learns one distribution and serves predictions on another.

Sources:
- Different code paths computing the same feature (offline Spark vs online Python).
- Different data sources (training pulls from S3, serving from the online store, and they're out of sync).
- Different preprocessing (different normalization constants, different categorical encoders).
- Different timestamp semantics (training uses the label's timestamp, serving uses request timestamp).

Detection:
- **Continuous parity checks** — for a sample of entities, compute the feature both ways and compare.
- **Production logging** — log the post-preprocessing model input tensor. Compare its distribution to the training set's distribution.
- **Feature store discipline** — a single feature definition that materializes into both stores eliminates the most common cause structurally.

**3. Give three examples of model failure modes that don't show up as exceptions or errors.**

- **Stale features** — the model is serving on data from 3 days ago because the feature pipeline broke. Predictions look numerically reasonable; accuracy degrades.
- **Concept drift** — the world's rules changed (e.g., COVID hit, fraud patterns shifted). Inputs look familiar; predictions don't match reality anymore.
- **Tokenizer/preprocessor mismatch** — the model loads the wrong tokenizer version. Outputs are syntactically valid but quality is degraded.

All three pass every system-level health check.

**4. You see prediction drift but no accuracy drop. What does this mean? Do you act on it?**

It can mean several things:
- **The world genuinely changed but the model still handles it correctly.** Drift in inputs doesn't necessarily mean the model's mapping from inputs to outputs is wrong.
- **Accuracy is delayed and the drop hasn't shown up yet.** If labels arrive in 30 days, the accuracy regression is still in the future.
- **The drift is in a feature the model doesn't rely on heavily** — the model is robust to it.

**Action:** treat prediction drift as a yellow flag, not a page. Investigate: which features drifted? Have business KPIs that arrive faster shown any signal? Has the upstream data pipeline changed? Run an offline replay with a recent retrained candidate to see if it would do better. Don't auto-rollback on prediction drift alone.

**5. What is a calibration curve, and why does it matter?**

A calibration curve plots predicted probability vs actual outcome rate. For a well-calibrated model, when it says "70% probability," about 70% of those predictions should be correct, and the curve lies on the diagonal.

Why it matters: downstream consumers of predictions often treat them as actual probabilities for thresholding, combining with other signals, or expected-value calculations. If the model is uncalibrated, all those uses produce wrong decisions even when the model's ranking is correct. Calibration can be fixed without retraining (Platt scaling, isotonic regression).

---

### Medium

**6. Labels arrive 30 days after predictions. How do you monitor model quality in the meantime?**

Build a layered monitoring strategy:

**Real-time / daily:**
- Prediction drift (PSI on output distribution vs baseline).
- Input feature drift.
- Feature freshness (any feature not updated as expected?).
- System metrics (latency, errors, GPU).

**Faster proxies for outcome:**
- Business KPIs that arrive faster than full labels (CTR vs purchase, click vs conversion).
- User feedback signals (thumbs up/down, complaints, support tickets).
- Synthetic monitoring — fixed canary inputs whose "correct" answers don't change; verify model still produces expected outputs.

**Comparison-based:**
- Shadow traffic against a recently retrained candidate; if its predictions diverge from prod's, the world may have changed.
- A/B test vs a fresh-baked candidate periodically.

**When labels eventually arrive (30 days later):**
- Daily join pipeline computes true accuracy by cohort and model version.
- Alarm on retrospective accuracy regression.
- Feed accuracy back into the retraining trigger.

The discipline: **you cannot wait for ground truth to detect problems.** All your real-time alarms are on proxies. Treat them as such — investigate when they fire; don't auto-rollback on a proxy alone unless the proxy is very high signal.

**7. Design a monitoring system for a credit-scoring model.**

Credit scoring has long label delays (months to years for defaults) and high regulatory scrutiny.

```
   Inference endpoint
        │
        ├── system metrics → CloudWatch + alarms
        │
        ├── prediction logs → S3 (every prediction with full features, score,
        │                          model version, applicant cohort, decision)
        │
        └── decisions → downstream loan system
                                │
                                ▼ (loans are issued)
                          ┌─────────────────────────────┐
                          │ Loan performance tracking    │
                          │  - payments / defaults       │
                          │  - delinquency events        │
                          └─────────┬───────────────────┘
                                    │ (continuous, over months)
                                    ▼
                          ┌─────────────────────────────┐
                          │ Daily join pipeline:         │
                          │  predictions + outcomes →    │
                          │  accuracy, calibration, etc. │
                          │  by cohort, model version    │
                          └─────────┬───────────────────┘
                                    │
                                    ▼
                          ┌─────────────────────────────┐
                          │ Reporting + alerting:        │
                          │  - per-cohort accuracy       │
                          │  - per-protected-group       │
                          │    metrics (fairness)        │
                          │  - calibration over time     │
                          │  - drift in input features   │
                          │  - drift in score dist       │
                          └─────────┬───────────────────┘
                                    │
                                    ▼
                          PagerDuty / regulatory reports
```

Specifics for credit:

- **Reserve a holdout** that bypasses the model (small % approved at random or by a rule). Provides unbiased ground truth on the full distribution, mitigating selection bias.
- **Fairness monitoring is non-negotiable.** Per-protected-group accuracy, calibration, approval rates. Required by regulators.
- **Calibration matters intensely** — thresholds for approve/deny rely on calibrated probabilities.
- **Model cards with documented expected performance** by demographic slice (Block 3).
- **Audit trail** — every decision tied to model version, input features, score. Regulators may ask why a specific applicant was denied; you need to answer.
- **Slow retraining cadence with strong evaluation gates** — credit models change behavior dramatically when retrained on new data; rapid retraining can cause instability.

**8. Your model's accuracy looks fine on aggregate, but a customer reports terrible quality. Walk through your investigation.**

The almost-always answer: aggregate hides a slice problem.

**Step 1: Get specific.** Which customer? What kind of inputs are they sending? What predictions are they getting? Look at their actual logged predictions.

**Step 2: Slice the metrics.** Recompute accuracy / drift / latency for that customer's slice specifically. Compare to overall. Repeat for related slices (their country, their app version, their tier).

**Step 3: Compare input distributions.** Is this customer's input distribution different from the training data? Different from the population? If yes, the model may be out of its training distribution for them.

**Step 4: Replay.** Take a sample of this customer's recent requests, run them through the model, examine the outputs. Are they obviously wrong? Or just suboptimal in a way the customer notices?

**Step 5: Check for recent changes.** Has anything changed for this customer recently — new app version, new feature flag, new product they're using?

**Step 6: Find the root cause class.** Common ones:
- **Out-of-distribution inputs** (customer in a region the model wasn't trained on).
- **Stale features** specific to this customer.
- **A bug in customer-specific code path** (e.g., a personalization adapter loaded the wrong artifact).
- **Aggregation hides the issue** — model is bad for a slice, fine for the majority.

**Step 7: Add monitoring** for whatever you just discovered. The fact that this took customer complaint to surface means your monitoring missed a class of problem.

**9. Design A/B testing for a fraud detection model where false positives cost customer trust and false negatives cost money.**

This is a classic asymmetric-cost problem. Standard A/B (split traffic 50/50, measure aggregate KPI) is incomplete.

**Design:**

- **Primary metric:** $ saved from blocked fraud minus $ lost from blocked-legit-transactions (with a multiplier for soft costs like customer churn).
- **Guardrail metrics:**
  - False positive rate (legit transactions blocked).
  - Customer-impact metric (churn, customer service tickets per blocked transaction).
  - Latency.
  - Fairness across cohorts (don't disproportionately block one country/age group).
- **Traffic split:** start small (1% candidate / 99% control) and ramp up only as guardrails hold.
- **Holdout:** maintain a permanent small holdout (say 1%) that always uses the prior model, for long-term comparison.
- **Time window:** long enough for the slower-arriving signal (chargebacks) to accumulate — typically multi-week.
- **Stop conditions:** automatic rollback if false-positive rate exceeds threshold; pause if fairness metrics regress; abandon if primary metric is significantly negative after sufficient power.

**Operational additions:**
- **Per-segment monitoring** during the test — a global win can hide a regional loss.
- **Shadow logging** — even on the control arm, run the candidate's prediction and log it. Lets you build a counterfactual after the test.
- **Decision authority** — who declares the test successful? Define ahead of time.

**10. Set up monitoring for an LLM-based chatbot. What's different from a classifier?**

The LLM case is genuinely different because there's no clean "label" — outputs are open-ended text, and "correct" is subjective.

**System metrics (unchanged):** latency (TTFT and TPOT), throughput, error rate, GPU utilization, KV cache utilization, cost per request.

**Quality metrics (new):**
- **Refusal rate** — % of requests where the model refuses to answer. Sudden spike is a leading indicator of a broken system prompt or guardrail change.
- **Response length distribution** — sudden change in length distribution suggests something shifted.
- **Toxicity / harmful content rate** — automated classifier on outputs. Hard threshold = alert.
- **Hallucination rate** — for RAG systems, the fraction of responses that contain claims not present in retrieved context. Hard to measure perfectly; usually done via sampling + human eval or an LLM judge.
- **Latency to first token** (different from total latency) — this is what users perceive.
- **Token cost per conversation** — runaway cost from long-context conversations.

**Sampled evaluation:**
- **Periodic golden-set evaluation** — run a fixed set of representative prompts, score outputs (with an LLM judge or human review on a sample). Alarm if golden-set score regresses.
- **LLM-as-judge** for ongoing quality monitoring — sample production outputs, evaluate with a strong judge model on rubrics like helpfulness, accuracy, harmlessness.
- **User feedback** — thumbs up/down, regenerate clicks, conversation abandonment. These are noisy but real signal.

**Drift:**
- **Input drift** — what are users asking? If query distribution shifts, model may be out of distribution.
- **Output drift** — has the response distribution changed (e.g., more refusals, longer responses)?

**Safety-specific:**
- **Jailbreak attempts** — track patterns that suggest adversarial use.
- **Prompt injection detection** — for RAG systems, retrieved context can contain instructions; monitor for behavior changes.

**Key insight:** the absence of binary labels means you rely much more heavily on **proxy signals + sampled evaluation with LLM judges + user feedback**, and you accept more noise in your monitoring.

**11. How would you implement an SLO-based release strategy for ML?**

Borrowed from SRE practice, adapted to ML:

**Define SLOs covering both system and quality:**
- System: p99 latency, availability, error rate.
- Quality: prediction drift threshold, weekly accuracy delta vs baseline, per-slice accuracy.

**Compute the error budget.** "p99 latency < 100ms 99.5% of the time" means you can be over budget 0.5% of the time — that's your monthly budget.

**Tie release velocity to budget consumption:**
- Budget healthy → ship freely, including aggressive experiments.
- Budget under pressure (say 50% consumed mid-month) → require sign-off for non-critical changes.
- Budget exhausted → freeze on non-reliability work; focus team on stabilization.

**Apply to model promotion:** a candidate model that passes offline eval but consumes a chunk of the quality SLO budget (e.g., per-slice accuracy on cohort X regresses) doesn't get promoted, even if aggregate metrics improve.

**Why this works for ML:** ML changes are inherently risky, and ML teams have a tendency to ship-ship-ship. Tying velocity to measured reliability creates the right tradeoff at the system level rather than relying on individual judgment.

**12. Walk through how you'd detect data leakage in a model that's already in production.**

Data leakage = the model's training set contained information that wouldn't be available at prediction time. Signs in production:

- **Offline accuracy >> online accuracy.** The classic symptom.
- **Specific feature suspiciously dominant in importance.** If a feature contributes disproportionately to prediction, suspect leakage.
- **Performance varies wildly between similar-looking inputs.** Could indicate the leaky feature is the actual signal.

**Investigation:**
- **Audit feature definitions.** For each feature, ask: "was this value really known at prediction time, or did training accidentally use a value computed later?"
- **Common culprits:**
  - Rolling aggregates that include the label's time window.
  - Features computed from the same event being predicted.
  - Joining with a table that gets updated post-fact (e.g., a "lifetime value" snapshot that includes the predicted-on transaction).
  - Test-set contamination — same entity in train and test splits.
- **Re-derive the training set with strict point-in-time correctness** (Block 1 §5). Retrain. Compare offline accuracy. If it drops dramatically and online performance improves, leakage was the cause.

**Fix:**
- Remove the leaky feature.
- Tighten the feature pipeline's time-handling.
- Add point-in-time-correctness tests.
- Add a validation step that re-derives some predictions historically and compares — leakage often shows up as "model predicts perfectly on training-time-leaked data."

This is also a Block 1 question; in monitoring terms, the signal is **the offline-vs-online accuracy gap** and any anomaly in feature importance.

---

### Harder

**13. Your model serves 100M users. Aggregate accuracy is steady, but you suspect performance has degraded for a subset. Design the monitoring to catch this.**

This is the per-slice monitoring problem at scale.

**Step 1 — define the slices that matter.** Talk to product, business, and on-call. Common slices:
- Geographic (country, region).
- Customer tier / cohort.
- App version / device class.
- User tenure (new, mid, long-term).
- Behavioral cluster (high vs low activity, by use case).
- Language / locale.

For 100M users, you might end up with hundreds of slices.

**Step 2 — set up per-slice metric computation.**
- Daily batch job joins predictions with labels (delayed), computes accuracy / KPI per slice.
- Output table: `(date, slice_dim, slice_value, metric, value)`.
- Stored in a warehouse or evaluation-store.

**Step 3 — alarms on per-slice regression.**
- For each slice with sufficient sample size (>N events), alarm if its metric drops by X% relative to its own 30-day baseline.
- Use a statistical test, not raw deltas — small slices are noisy.
- Alert routing per slice owner (e.g., country-specific regressions go to that country's product team).

**Step 4 — proactive slice discovery.**
- Periodically run anomaly detection across many slice combinations to find ones you didn't think to monitor. (Slice intersections are where bugs often hide — "Brazilian Android users on app version 5.x.")
- ML-driven slice search: train a classifier to distinguish "well-served users" from "poorly-served users"; the most predictive features are your bad-slice indicators.

**Step 5 — exception process.**
- Some slice degradations are expected (e.g., a deprecated locale). Document accepted exceptions; suppress those alarms.

**Step 6 — close the loop.**
- Slices that regress trigger investigation: are inputs different for this slice? Are features stale? Did a recent change affect them disproportionately?
- Feed slice performance into model promotion: a candidate that improves aggregate but regresses any monitored slice >X% is blocked from promotion.

**Operational reality:** at 100M users, you can never monitor every slice combination. The discipline is **monitor the slices business cares about + discover new ones systematically + accept that you'll always miss some**.

**14. Design a system that automatically rolls back a model when it detects degradation.**

Auto-rollback is high-leverage but dangerous. Get it wrong and you're flapping models in and out of production.

**Architecture:**

```
   Production endpoint serving Model v17 (current)
        │
        ├── prediction logs
        ├── system metrics
        └── (eventually) labels
                 │
                 ▼
   Monitoring pipeline computes:
     - latency / error rate over rolling window
     - prediction drift vs baseline
     - business KPIs (CTR, conversion, etc.)
     - (when labels arrive) accuracy on recent cohort
                 │
                 ▼
   Rollback decision engine:
     - is this a "fast signal" (latency, errors)?
        → threshold + duration check → trigger
     - is this a "medium signal" (prediction drift, KPI)?
        → statistical test, multi-window confirmation → trigger
     - is this a "slow signal" (accuracy)?
        → magnitude check, sample-size check → trigger
                 │
                 ▼
   Rollback executor:
     - look up previous-production version in registry
     - shift traffic gradually back: 10% → 50% → 100%
     - notify on-call and pause auto-promotion
     - file an automated incident
```

**Design principles:**

- **Different speeds for different signals.** Latency spikes get instant rollback. Prediction drift requires multi-window confirmation (avoid false positives). Accuracy regressions require careful magnitude / sample-size gating.
- **Gradual rollback, not instant flip.** Same canary discipline as forward deploy — shift traffic over minutes, not all at once.
- **Single-tripwire prevention.** No single metric should auto-rollback unless it's catastrophic (e.g., error rate above 50%). For everything else, require multiple corroborating signals.
- **Cool-down period.** After a rollback, don't auto-rollback again for N hours. Avoid flapping.
- **Hard stop after multiple rollbacks.** If we've auto-rolled-back twice in a week, disable auto-rollback and require human intervention. Something deeper is wrong.
- **Always page a human.** Auto-rollback is "the system protected itself," not "no humans need to know." The on-call needs to investigate the root cause.

**Things to avoid:**
- **Auto-rollback on prediction drift alone.** Too noisy — drift can be benign (real-world change the model handles fine).
- **Rolling back when the cause isn't the model.** If errors spike because the feature pipeline is broken, rollback won't help — the new model will be just as broken.

**15. Your team's monitoring alerts fire 50 times a week and engineers are ignoring them. Fix this.**

This is alert fatigue, the silent killer of monitoring discipline.

**Diagnose:**
- Pull a week's worth of alerts. Categorize each:
  - True positive (real problem, needed action).
  - True positive but no action available (the alert isn't actionable).
  - False positive (noise, no real problem).
  - Duplicate (same root cause as another firing alert).
- Distribution probably looks like 5% real-actionable, 20% real-but-not-actionable, 50% false positive, 25% duplicate.

**Fix categorically:**

- **False positives → adjust thresholds.** Most thresholds are set too tight at the start. Tune to the noise level of the metric.
- **Duplicates → aggregate.** If 10 alerts fire when one upstream system fails, build a meta-alert and suppress the children.
- **Not-actionable → kill or rewrite.** "Disk usage at 70%" with no runbook is useless. Either define what to do, or delete the alert.
- **Real-actionable but noisy → require duration.** "Latency p99 > SLO" should fire only if it persists for N minutes, not on a single spike.

**Build the discipline:**
- **Every alert has an owner team.** Unowned alerts get killed.
- **Every alert has a runbook.** No runbook = no alert.
- **Quarterly alert review.** What fired? What was useful? Kill the noise.
- **Alert SLOs** — the team should agree on a max alert volume per week. If you exceed it, you stop adding alerts and start tuning.
- **Severity tiers.** Pages (wake someone up) vs tickets (look at tomorrow) vs FYIs (logged only).

**Cultural fix:**
- Make it socially acceptable to delete or quiet alerts. Engineers should be rewarded for reducing alert volume while improving system reliability, not for adding more alerts.

After this work, alert volume usually drops 80%+ with no loss of real signal. Engineers start trusting alerts again because each one is meaningful.

**16. How do you monitor a system of multiple models that depend on each other (e.g., a recommendation funnel with retrieval → ranking → re-ranking)?**

Multi-model systems compound failure modes: each model has its own failures, and they interact.

**Per-model monitoring (standard):**
- Each model gets its own latency, error rate, drift, quality monitoring.

**Joint monitoring:**

- **End-to-end metrics.** Treat the whole funnel as a service. Measure end-to-end latency, end-to-end quality (final business KPI like clicks). End-to-end metrics catch interactions that per-model metrics miss.
- **Stage-wise quality.** For each handoff between models, measure quality. "Did retrieval return relevant candidates?" If retrieval quality drops, ranking can't recover.
- **Bottleneck detection.** Track per-stage latency contribution. When end-to-end p99 spikes, you know which stage is the cause.
- **Quality attribution.** When end-to-end quality drops, attribute it: was retrieval recall down? Was ranker precision down? Was re-ranker overriding good ranker outputs?

**Cascading failure detection:**
- **One model's input is another's output.** Drift in upstream's output is drift in downstream's input. Track this explicitly — if retrieval's distribution of candidates shifted, the ranker's monitoring should flag it.
- **Compounded delay** — if each model adds 20ms, and each occasionally spikes to 50ms, end-to-end p99 can blow out even when no individual model alarms.

**Coordinated rollout:**
- When you roll out a new retrieval model, monitor the ranker — it now sees a different distribution of candidates and may need its own thresholds adjusted.
- A/B tests should be at the funnel level when possible (assign users to full funnels), not at the per-model level which can have weird interaction effects.

**Failure mode-specific monitoring:**
- **Empty results from retrieval.** If retrieval returns 0 candidates, ranker has nothing to do; end user sees nothing. Track and alarm.
- **Default-only outputs from re-ranker.** If re-ranker falls back to a default for >N% of requests, something's wrong.

**Single dashboard:** every stage's metrics on one screen, color-coded. On-call should be able to see "all green" or "stage X has a problem" in one glance.

**17. A regulator asks you to prove your model has not been biased against a protected group over the past year. What infrastructure do you need to answer this?**

This is the model governance + monitoring + lineage question rolled together.

**What you need to be able to demonstrate:**

1. **Which model(s) were in production** for each day in the past year.
2. **What decisions each model made**, segmented by protected group.
3. **Per-protected-group metrics over time** — selection rates, accuracy, calibration, false-positive / false-negative rates.
4. **The training data used** for each model version — was it representative? Were protected groups proportionally represented?
5. **The bias evaluation** done before each model was promoted — what was measured, what thresholds were applied.
6. **Any incidents** related to bias and how they were resolved.

**Required infrastructure:**

- **Model registry with versioning** (Block 3) — answers "what was in prod and when."
- **Deployment history** logged with timestamps and which model served what fraction of traffic.
- **Prediction logs** retained for the full audit window (a year) with the protected group attribute (or a key joining back to it) — answers "what decisions did the model make."
- **Lineage** linking each model to training run → dataset version → input data sources — answers "what did this model see during training."
- **Daily per-group fairness evaluation** (computed and stored) — answers "how did the model perform per group on each day."
- **Model cards** (Block 3) for each model version with documented bias evaluation at promotion time.
- **Audit log** of model promotion decisions — who approved, what was reviewed.
- **Drift reports** showing how the protected-group distribution evolved over time (if your population's group composition changed, that affects interpretation).

**Operational practices to back this up:**
- Periodic fairness audits — internal team reviews fairness metrics quarterly.
- Documented thresholds — "demographic parity ratio must be > 0.8" is policy, not aspiration.
- Independent oversight where required (often an AI ethics review board).

**For the actual regulator answer:**
- Generate a report from the evaluation history table showing per-group metrics over the year.
- Cite specific model versions for periods of interest.
- Document any periods where metrics fell outside policy thresholds and how they were addressed.

**The infra investment is upfront** but pays off massively when the auditor / regulator / lawyer / journalist asks the question. Teams without this infrastructure end up either fabricating answers (very bad) or saying "we don't know" (also very bad).

---

## 15. Exercises

### Exercise A (15 min) — Monitoring checklist for a real model

Pick a model you (or your team) has shipped. Write the monitoring you have today, then write the monitoring you'd have ideally. For each gap, estimate effort to close. Identify the top 3 gaps that have the highest risk-reduction-per-effort ratio.

### Exercise B (10 min) — Design alarms for a fraud model

Define the alarms you'd configure for a fraud detection model. For each:
- The metric.
- The threshold and window.
- The severity (page vs ticket).
- A 2-line runbook.

Aim for 5-8 alarms total. Resist the urge to add more.

### Exercise C (15 min) — Drift investigation walkthrough

You get paged: "prediction drift PSI = 0.31 on the conversion-rate model, fired at 03:14." Write the step-by-step investigation, including:
- The first commands / dashboards you'd open.
- The hypotheses you'd test, in order.
- The data you'd join to confirm or refute each.
- The decision criteria for "rollback now" vs "monitor and investigate."

---

## 16. Recap — the spine of Block 6

- **System metrics tell you the model is running. Model metrics tell you it's working.** You need both.
- **Drift comes in four flavors** (data, concept, prediction, label). Each is detected differently; each implies different action.
- **The ground-truth delay problem** is the defining challenge of ML monitoring. When labels arrive in days/months/years, you rely on prediction drift, business KPIs, shadow comparison, and synthetic monitoring as proxies — never as ground truth, but as the only real-time signal you have.
- **Logging predictions** with model version, features, and outputs is the substrate that everything else depends on. Without it, you can't compute drift, you can't debug, you can't audit.
- **Slice-aware monitoring** is essential — aggregate metrics hide cohort-level failures, which are exactly the failures customers notice first.
- **Calibration** matters whenever downstream consumers treat predicted probabilities as actual probabilities.
- **Fairness monitoring** is increasingly mandatory for human-impact models.
- **Alerts must be designed deliberately** — runbook + owner + threshold + severity. Alert fatigue is more dangerous than no alerts.
- **SLOs and error budgets** are the SRE discipline applied to ML — define what "good enough" means, measure consumption, tie release velocity to consumption.
- **Auto-rollback is high-leverage but dangerous** — require multiple corroborating signals, cool-downs, and always page a human.
- The single most important interview-level distinction: **you do not measure ML model quality the way you measure software quality**. Software either works or throws errors; models silently degrade. Monitoring is the discipline that makes silent degradation visible.

---

**Next:** [Block 7 — System Design Practice](07_system_design_practice.md)
