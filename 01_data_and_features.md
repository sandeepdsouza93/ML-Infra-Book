# Block 1 — Data & Feature Infrastructure (60–90 min)

> **Goal:** Build a deep understanding of how raw data becomes model-ready features, the storage layers involved, how feature stores work, and the subtle bugs (training/serving skew, point-in-time leakage) that good infrastructure is designed to prevent.

---

## Why this block matters

Most ML system failures in production are not model failures — they are **data failures**. A model that scored 0.95 AUC in offline evaluation can drop to 0.70 in production because:

- The data it gets at serving time isn't quite the data it was trained on.
- A feature it depends on is stale, missing, or computed slightly differently.
- The training set included information that wouldn't have been available at the moment of prediction.

This block covers the infrastructure that makes those failure modes structurally impossible — or at least makes them visible.

---

## 1. Data storage layers

Before features come tables. Before tables comes raw data. The industry has converged on three patterns:

### 1.1 Data lake

A **data lake** is cheap object storage holding raw, append-only data in open file formats (Parquet, ORC, JSON, Avro, plain logs).

**Characteristics:**
- **Schema on read** — you don't declare a schema when you write data. You interpret it when you read. Flexible but error-prone.
- **Open formats** — anyone with the right library can read the files. No vendor lock-in.
- **Cheap per byte** — S3 is roughly $0.023/GB/month. You can keep years of data without going bankrupt.
- **Workload fit** — batch processing (Spark, Trino, Athena), ML training data, log archival, raw event storage.

**Limitations:**
- No transactional guarantees. Two writers can produce inconsistent state.
- No indexing — full scans are common.
- "Small file problem" — many tiny files kill query performance.
- No native concept of update or delete; you rewrite partitions.

**Reference tech:** S3, GCS, Azure Blob, HDFS.

### 1.2 Data warehouse

A **data warehouse** is a managed, structured database optimized for analytics (OLAP).

**Characteristics:**
- **Schema on write** — you declare the table shape; writes that don't conform are rejected.
- **Columnar storage** — column-oriented layout for fast aggregations.
- **Transactional** — ACID guarantees, atomic loads.
- **Optimized for SQL analytics** — joins, group-bys, window functions at scale.
- **Workload fit** — BI dashboards, business reporting, governed analytics.

**Limitations:**
- More expensive per byte than a lake (you pay for the managed query engine).
- Less flexible — you must define the schema up front, harder to handle raw/unstructured data.
- Some warehouses make it hard to bring in custom compute (ML training, custom code).

**Reference tech:** Redshift, Snowflake, BigQuery, Databricks SQL Warehouse.

### 1.3 Lakehouse

A **lakehouse** is the modern compromise: keep the lake's cheap open storage, but layer on warehouse-like features using **open table formats**.

The open table formats — **Apache Iceberg, Delta Lake, Apache Hudi** — sit on top of Parquet files in S3 and add:

- **ACID transactions** — atomic appends, deletes, updates.
- **Schema evolution** — add/rename columns without rewriting history.
- **Time travel** — query "the table as it was on March 1."
- **Hidden partitioning** — query optimizer handles partition logic; you don't have to know it.
- **Compaction** — merge small files in the background.
- **Branching / snapshots** — versioned datasets that can be branched and tagged.

**Why this matters for ML:** time travel and immutable snapshots give you **reproducible training datasets** without copying data. You train on "snapshot abc123" today; you can retrain on the exact same snapshot a year from now.

**Reference tech:** Iceberg + S3 + Glue Catalog (AWS), Delta on Databricks, Hudi on EMR.

### Comparison

| Property                  | Data lake (raw)       | Data warehouse       | Lakehouse                  |
|---------------------------|------------------------|----------------------|-----------------------------|
| Storage cost              | Lowest                 | High                 | Low (lake storage)          |
| Compute coupling          | Decoupled              | Coupled              | Decoupled                   |
| ACID?                     | No                     | Yes                  | Yes (via table format)      |
| Schema enforcement        | None (on read)         | Strict (on write)    | Configurable                |
| Time travel               | Manual (snapshots)     | Limited              | Native                      |
| Best for ML?              | Raw data archive       | Hard to use directly | **Yes** — modern default    |

**Interview line:** "We store raw events in S3. We curate them into Iceberg tables in S3, so we get warehouse-like guarantees on lake-priced storage, with time-travel-based reproducibility for training data."

---

## 2. Ingestion: getting data in

### 2.1 Batch ingestion

Periodic jobs that move data from source systems into the lake/warehouse.

**Examples:**
- Nightly export from a transactional database (Postgres → S3 via Debezium snapshot + Glue).
- Daily aggregation of yesterday's logs.
- Hourly load of partner-provided CSVs into Redshift.

**Pros:**
- Conceptually simple. Easy to reason about idempotency, retries, and backfills.
- High throughput per unit cost (sequential I/O, large objects).
- Easy to test — replay a day's job locally.

**Cons:**
- Latency = window size. A "daily" pipeline means features can be up to 24 hours stale.
- Big jobs fail in big ways. A bad hour can poison a day's worth of features.

**When to use:** anything where minute-to-hour staleness is acceptable. The default until proven otherwise.

### 2.2 Streaming ingestion

Long-running consumers that process events as they arrive.

**Examples:**
- Kafka → Flink → online feature store (rolling 5-minute counts).
- Kinesis → Lambda → DynamoDB (per-user state).
- Server logs → MSK → real-time alerting.

**Pros:**
- Low latency — seconds to milliseconds end-to-end.
- Even resource usage over time (no nightly spike).
- Required for use cases where staleness equals wrongness (fraud, real-time recs).

**Cons:**
- Much harder to reason about. Welcome to the world of:
  - **Exactly-once semantics** (vs at-least-once with dedup; vs at-most-once if you don't care about loss).
  - **Watermarks** — "how late is too late?" You need a policy for late events.
  - **State management** — your stateful operators (windowed aggregates) need durable, recoverable state.
  - **Out-of-order events** — events do not arrive in order. Your logic must be robust to that.
  - **Backfills** — replaying a streaming job for historical data is significantly more complex than re-running a batch job. Usually requires a separate batch pipeline for historical computation.

**When to use:** when staleness is unacceptable, or when downstream consumers need a stream (Kafka → Kafka).

### 2.3 Hybrid: the Lambda and Kappa architectures

Historically:

- **Lambda architecture** — run *both* a batch pipeline (for historical correctness) and a streaming pipeline (for low-latency current values), then unify them at query time. Maintenance nightmare: you have two implementations of the same logic.
- **Kappa architecture** — only streaming. Reprocess history by replaying the log. Conceptually clean but requires the message bus to retain enough history.

Modern feature stores try to give you the *interface* of Lambda (offline + online consistent) without the duplicated-code burden, by sharing the **feature definition** across both paths (more on this in §4).

### 2.4 CDC — Change Data Capture

A specific ingestion pattern: capture every insert/update/delete from a source database (usually by reading the database's write-ahead log) and stream it to the lake/warehouse.

**Why it matters for ML:** lets you maintain a near-real-time mirror of operational data without putting query load on the production DB. Common tools: Debezium, AWS DMS, Fivetran.

---

## 3. Feature engineering pipelines

The work of turning raw data into model-ready features.

### 3.1 What is a feature?

A **feature** is a numeric or categorical value derived from raw data, used as model input. Examples:

- `user_age_years` — derived from `birth_date`.
- `purchases_last_7_days` — a window aggregate.
- `user_country_code` — a categorical from the user table.
- `embedding_user_v3` — a learned vector representation.
- `ratio_session_duration_to_avg` — a derived ratio that captures relative behavior.

Features are the contract between the data side and the model side.

### 3.2 Feature pipelines as DAGs

A feature pipeline is a directed acyclic graph of transformations, typically expressed in Spark, SQL, or a streaming framework.

Each node:
- Takes typed inputs (table references or stream topics).
- Applies a transformation (filter, join, aggregate, window, UDF).
- Produces typed outputs.

### 3.3 Properties a feature pipeline must have

**Idempotency.** Re-running for the same date or input partition produces the same output. Without this, retries (which *will* happen) corrupt your data.

> *Anti-pattern:* a pipeline that `INSERT`s into a table on every run, doubling rows on retry. Use `INSERT OVERWRITE PARTITION` (or `MERGE`) instead.

**Determinism.** Same inputs → same outputs. Avoid `current_timestamp()` mid-pipeline (use the partition date as the "now"). Avoid non-deterministic UDFs.

**Backfillability.** When you add a new feature, you need to compute it for all historical dates so training can use it. Pipelines should be parameterized by date range and run safely for any window in history.

**Partitioning.** Output tables are partitioned by date (and sometimes other keys) so:
- Downstream readers can skip irrelevant data.
- Re-runs only touch one partition at a time.
- Storage cost stays manageable as data grows.

**Schema discipline.** Use a schema registry or table format that enforces column types. Silent type coercions (string → int → null) are a common source of data bugs.

### 3.4 Common transformation patterns

- **Joins** — combining facts (events) with dimensions (entities). Be careful about join cardinality.
- **Aggregations** — counts, sums, averages by entity.
- **Window functions** — rolling sums, ranks, percentiles over time.
- **Sessionization** — grouping events into sessions based on inactivity gaps.
- **Imputation** — filling missing values. Strategy matters: zero, mean, median, "missing" indicator, model-based.
- **Normalization / standardization** — z-scoring or min-max scaling. **Must be applied identically at training and serving.**
- **Encoding** — one-hot, target encoding, hashing trick for high-cardinality categoricals.
- **Embedding** — using a learned representation as a feature (often from an upstream model).

### 3.5 Streaming feature computation

Rolling features (e.g., "purchases in the last 24 hours") computed on a stream require state. Frameworks like Flink, Kafka Streams, and Spark Structured Streaming maintain this state and produce continuously updated feature values.

Key concerns:
- **Window types**: tumbling (non-overlapping), sliding (overlapping), session (gap-based).
- **State backend**: where the rolling state lives (RocksDB on disk, often). Must be checkpointed for recovery.
- **Late data**: events arriving after the window has closed. You can drop them, side-output them, or update past windows (expensive).

---

## 4. Feature stores (the heart of this block)

If you remember one thing from Block 1: **the feature store solves training/serving skew and point-in-time correctness, by enforcing one feature definition that materializes into two storage layers**.

### 4.1 The two-store architecture

```
                  ┌─────────────────────────┐
                  │   Feature definition    │
                  │   (single source of     │
                  │   truth — code or DSL)  │
                  └───────────┬─────────────┘
                              │
                  ┌───────────┴────────────┐
                  ▼                        ▼
        ┌──────────────────┐     ┌──────────────────┐
        │  Offline store   │     │  Online store    │
        │                  │     │                  │
        │ Historical, bulk │     │ Latest value per │
        │ time-series of   │     │ entity, low-     │
        │ feature values   │     │ latency lookup   │
        │                  │     │                  │
        │ S3 + Iceberg/    │     │ DynamoDB, Redis, │
        │ Parquet          │     │ Cassandra        │
        └────────┬─────────┘     └────────┬─────────┘
                 │                        │
                 ▼                        ▼
        Training pipeline         Inference endpoint
        (point-in-time joins      (get_online_features
         over millions of rows)    by entity_id, p99 ~ms)
```

### 4.2 Why two stores

The two access patterns are nearly opposite:

| Dimension          | Offline (training)              | Online (inference)              |
|--------------------|----------------------------------|----------------------------------|
| Rows per query     | Millions (whole training set)    | One (this user's features)       |
| Latency tolerance  | Minutes is fine                  | < 10 ms                          |
| Storage cost goal  | Cheap per TB                     | Cheap per lookup                 |
| Typical engine     | Columnar Parquet on S3           | KV store (DynamoDB, Redis)       |
| Concurrency        | Few large readers                | Tens of thousands of QPS         |
| Mutability         | Append-only history              | Latest-value, frequently updated |

No single technology is great at both, so the feature store maintains both and keeps them in sync.

### 4.3 Materialization

The mechanism that fills the two stores from the feature definition is called **materialization**.

- **Batch materialization** — a Spark job reads source data, computes features for a date partition, writes both stores. Run on a schedule.
- **Stream materialization** — a streaming job (Flink/Kinesis Analytics) updates the online store continuously as new events arrive, with periodic offload to the offline store for historical record.
- **On-demand / request-time** — some features depend on request-time inputs (e.g., distance between requesting user and a candidate item). These are computed at serving time, but their *definition* still lives in the feature store so it's reusable.

### 4.4 Problems the feature store solves

**A. Training/serving skew.**
The same logical feature ("avg purchase value over 7 days") is computed *once* by the materialization job. Serving code never recomputes — it reads. Structurally eliminates the "two implementations diverge" failure mode.

**B. Point-in-time correctness (see §5).**
The offline store contains a *history* of feature values with timestamps. Training data generation joins labels with features **as they were at the label's timestamp**, not as they are now.

**C. Feature reuse and discovery.**
Features are named, documented, owned, versioned. Another team can find your `user_lifetime_value_v2` in the catalog and reuse it without re-implementing.

**D. Operational concerns.**
- **Freshness monitoring** — alert if the online store hasn't updated in N minutes.
- **Backfill orchestration** — request "compute this feature for the last 90 days" and the platform handles parallelization.
- **Lineage** — given a model, list which features it consumes; given a feature, list which models consume it.

### 4.5 What a feature store is *not*

- Not a model registry (Block 3).
- Not a data warehouse — it sits on top of one, exposing entity-indexed feature views.
- Not a free lunch — you still write the definitions, deal with backfills, and pay for the dual storage.

### 4.6 Reference tech

| Tool                       | Notes                                                                     |
|----------------------------|---------------------------------------------------------------------------|
| **SageMaker Feature Store**| AWS managed. Offline → S3 (Iceberg). Online → DynamoDB-backed.            |
| **Feast**                  | Open source. Pluggable backends (Redshift/BigQuery offline; Redis/DynamoDB online). |
| **Tecton**                 | Managed, opinionated, strong streaming feature support.                   |
| **Hopsworks**              | Open source + commercial, integrates with Spark/Flink.                    |
| **Databricks Feature Store**| Native to Databricks, tied to Unity Catalog.                              |

---

## 5. Point-in-time correctness (data leakage's #1 cause)

The single most common subtle data bug in ML systems.

### 5.1 The problem

You're building training data for a model that predicts "will user X click on ad Y at time T?"

The naive approach:
```sql
SELECT
  l.user_id, l.ad_id, l.timestamp, l.clicked,
  f.last_7d_clicks,
  f.last_7d_impressions
FROM labels l
JOIN features f ON l.user_id = f.user_id
```

Looks fine. Except: which version of `last_7d_clicks` does it join? The current value? Then for a label from 30 days ago, you've just injected information from the future. The "feature" includes data that hadn't happened yet at prediction time.

The result: a model that looks fantastic offline (because it has cheated) and falls flat in production.

### 5.2 The fix: point-in-time joins

You need an **as-of join**: "for each label, give me the feature value as it was at the label's timestamp."

Conceptually:
```sql
SELECT
  l.user_id, l.ad_id, l.timestamp, l.clicked,
  f.last_7d_clicks
FROM labels l
LEFT JOIN feature_history f
  ON l.user_id = f.user_id
  AND f.feature_timestamp = (
    SELECT MAX(feature_timestamp)
    FROM feature_history f2
    WHERE f2.user_id = l.user_id
      AND f2.feature_timestamp <= l.timestamp
  )
```

In practice, feature stores and frameworks (Spark, Pandas with `merge_asof`) provide native point-in-time join primitives so you don't write this by hand.

### 5.3 Why it requires history

To answer "feature value at time T," the offline store must keep a **time-series history** of every feature, not just the latest value. This is a big reason offline stores are large and append-only.

### 5.4 Related leakage failure modes

Even with point-in-time joins, you can still leak. Watch out for:

- **Label leakage in features.** A feature that secretly encodes the label. Example: "did the user have a chargeback in the last 30 days" while predicting fraud on transactions in that same window.
- **Future-derived statistics in normalization.** Normalizing a feature using the mean/std of the *entire* dataset, including the validation/test rows. Always compute normalization stats on training data only.
- **Group leakage.** Same entity in both train and test splits. If a user has 10 sessions and 8 are in train, 2 in test, the model has memorized that user.
- **Time leakage in splits.** Train/test split by random sampling instead of by time. Always split by time for time-evolving systems.

---

## 6. Backfills (the unsung hero of ML data platforms)

When you add a new feature, the training pipeline needs it for **all of history**, not just from "now" onward. Backfilling is the act of computing past values of a feature.

### Why backfills are hard
- **Volume.** "Compute this feature for 365 days × millions of entities" is a lot of compute.
- **Skew.** Some days have 10× the data of others (e.g., Black Friday). Naive parallelism wastes resources.
- **Cost.** Backfills can blow up cloud bills if uncapped.
- **Source data availability.** The raw data needed to compute past feature values must still exist. (This is one reason raw events stay in cheap lake storage indefinitely.)
- **Definition stability.** If you change the feature definition mid-backfill, your training set ends up half-old, half-new.

### Backfill strategies
- **Date-partitioned parallel.** Run one job per date partition in parallel, up to a concurrency cap.
- **Idempotent overwrite.** Each partition is recomputed via `INSERT OVERWRITE`, so retries are safe.
- **Compute-once-serve-many.** Backfill once into the offline store; never recompute in training scripts.
- **Versioned feature names.** If a feature's logic changes, ship it as `feature_v2` rather than mutating `feature` — old models stay valid.

---

## 7. Data quality

Bad data silently degrades models. A data quality layer should:

- **Validate schemas** — types, nullability, referential integrity.
- **Check distributions** — alert if a categorical's value frequencies shift dramatically day over day.
- **Check freshness** — alert if a table or stream hasn't updated in N minutes.
- **Check volumes** — alert if today's row count is < 50% or > 200% of the historical baseline.
- **Track lineage** — when a table goes bad, identify all downstream consumers.

**Reference tools:** Great Expectations, Deequ (AWS), Monte Carlo, Soda. AWS Glue Data Quality.

This sits at the boundary between data engineering and ML engineering. The ML team usually doesn't own these tools but absolutely depends on them.

---

## 8. AWS reference architecture for this block

A typical AWS-shaped data + feature stack:

```
 Source systems
   │
   ├── App events ──► Kinesis Data Streams ──┐
   │                                          │
   ├── DB CDC ──────► DMS / Debezium ────────┤
   │                                          │
   └── Files / S3 partner drops ─────────────┤
                                              ▼
                                      ┌────────────────┐
                                      │ S3 raw zone    │
                                      │ (Parquet/JSON, │
                                      │  partitioned   │
                                      │  by ingest day)│
                                      └───────┬────────┘
                                              │
                                  Glue / EMR (Spark batch ETL)
                                  Flink / Kinesis Analytics (stream)
                                              │
                                              ▼
                                      ┌────────────────┐
                                      │ S3 curated zone│
                                      │ (Iceberg tables│
                                      │  via Glue      │
                                      │  Catalog)      │
                                      └───────┬────────┘
                                              │
                              (feature materialization jobs)
                                              │
                       ┌──────────────────────┴──────────────────────┐
                       ▼                                              ▼
              ┌────────────────────┐                        ┌────────────────────┐
              │ SageMaker Feature  │                        │ SageMaker Feature  │
              │ Store — offline    │                        │ Store — online     │
              │ (S3)               │                        │ (DDB-backed)       │
              └─────────┬──────────┘                        └─────────┬──────────┘
                        │                                              │
                        ▼                                              ▼
               Training jobs                                  Inference endpoint
               (point-in-time joins)                          (single-entity lookup)
```

Orchestration sits across the top: **MWAA (Airflow)** or **Step Functions** schedules and monitors the ETL DAG.

---

## 9. Tradeoffs and decisions you'll be asked about

### Batch vs streaming for a given feature
- Acceptable staleness > minutes? **Batch.** Simpler, cheaper, easier to backfill.
- Need second-level freshness? **Streaming.** Pay the operational tax for the latency.
- Common pattern: streaming for the small set of latency-critical features, batch for everything else.

### Lake vs warehouse vs lakehouse
- Heavy SQL analytics, governed access, mostly business reporting? Warehouse.
- Petabyte-scale, mixed workloads, ML training, custom compute? Lakehouse.
- Quick prototype, raw archive only? Lake.

### Build vs buy your feature store
- Small team, < 50 features, low scale? Feast (open source) or roll-your-own thin layer.
- Many teams, hundreds of features, strict SLOs, governance requirements? Managed (Tecton, SageMaker FS, Hopsworks, Databricks).

### Compute features per-request vs precompute
- Per-request: lets you use request-time inputs, no staleness, no storage cost. But latency budget shrinks; harder to reuse across models.
- Precompute: blazingly fast at serving (just a lookup), reusable, but introduces staleness and storage cost.

---

## 10. Common interview questions you should be able to answer

1. What is a feature store and why does it exist?
2. Walk me through how a single feature gets from a Kafka event to both training and serving.
3. What is training/serving skew? Give three concrete ways it can creep in.
4. What is point-in-time correctness, and what infrastructure enables it?
5. How would you backfill 90 days of a brand-new feature?
6. When would you choose streaming over batch for a feature? What are you giving up?
7. Lake vs warehouse vs lakehouse — when do you pick each, and what does each give up?
8. Your model is degrading in production. The model code hasn't changed. Walk me through your data-side investigation.
9. What does idempotency mean in an ETL pipeline and why does it matter?
10. How do you split train/validation/test for a time-evolving system, and why is random splitting wrong?

---

## 11. Exercises

### Exercise A (10 min) — Sketch the architecture
On paper, draw the AWS reference architecture above from memory. Annotate:
- Where point-in-time joins happen.
- Where training/serving skew is prevented.
- Where backfills run.
- Where you'd add data quality checks.

### Exercise B (10 min) — Design a feature
Pick a feature: **"average order value over the last 30 days for a user."**
Write out:
- Source tables / streams needed.
- Whether you'd compute it batch, streaming, or both, and why.
- How you'd store it in the offline store (schema with timestamps).
- How you'd store it in the online store (key, value).
- How a training query would do a point-in-time join.
- How a serving call would fetch it.

### Exercise C (10 min) — Find the leakage
You're predicting customer churn (will a user cancel in the next 30 days?). Your training data includes the feature `support_tickets_opened_last_30d`. The model gets 0.92 AUC offline, 0.65 in prod. What might be wrong? (Hint: are the 30 days *before* the prediction date, or *around* it?)

---

## 12. Recap — the spine of Block 1

- Raw data lives in cheap **object storage**; structure is added by **lakehouse table formats** (Iceberg).
- Data enters via **batch** (simple, high-throughput) or **streaming** (low-latency, complex).
- Features are produced by **idempotent, partitioned, backfillable DAGs** of transformations.
- The **feature store** is a single feature definition → two stores (**offline** for training, **online** for serving), eliminating training/serving skew.
- **Point-in-time correctness** prevents leakage by joining labels with feature values *as they were at the label's timestamp*.
- **Backfills** turn newly defined features into historical training data.
- **Data quality monitoring** is the immune system; without it, silent drift kills models.

---

**Next:** [Block 2 — Distributed Training](02_distributed_training.md)
