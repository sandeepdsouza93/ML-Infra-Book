# Block 2 — Distributed Training (90–120 min)

> **Goal:** Build a thorough understanding of why we distribute training, the parallelism strategies and how they combine, the communication primitives underneath, the hardware constraints that shape every decision, and the operational discipline of running large training jobs reliably. This is the meatiest block — take your time.

---

## Why this block matters

Distributed training is where ML engineering most directly meets systems engineering. The decisions you make here — which parallelism strategy, which collective op, which interconnect, which fault-tolerance pattern — determine whether a training run takes a week or a month, whether it costs $50K or $500K, and whether it finishes at all.

Three patterns motivate this entire block:

1. **Memory wall.** A 70B-parameter model in FP16 is ~140 GB just for weights. Add gradients, optimizer state, activations — easily 1 TB+ in total state. No single GPU has that.
2. **Throughput wall.** Even when the model fits, a single GPU might take months to process the training data. You parallelize for throughput.
3. **Communication wall.** Once you distribute, GPUs must coordinate. Whether the network can keep up with the math becomes the dominant constraint at scale.

Almost every interesting distributed-training tradeoff falls out of these three tensions.

This block sets up everything later: serving infrastructure (Block 4) inherits parallelism choices made here; experiment tracking (Block 5) captures the hyperparameters and metrics; model registry (Block 3) stores the artifacts; monitoring (Block 6) watches the resulting models. But none of those layers matter if training itself doesn't work.

---

## 1. Why distribute at all?

Two reasons that look similar but call for different solutions:

### 1.1 The model doesn't fit on one GPU (memory-driven distribution)

The components of a model's memory footprint during training, in FP16 mixed precision with Adam:

- **Weights (FP16):** `2N` bytes (N = parameter count)
- **Gradients (FP16):** `2N` bytes
- **Optimizer state (Adam: FP32 first moment + second moment + master weights):** `~12N` bytes
- **Total static state:** `~16N` bytes

For a 7B model: ~112 GB just for the static state. Plus activations during the forward pass (tens of GB depending on batch size and sequence length). An 80 GB H100 cannot hold it.

For a 70B model: ~1.1 TB of static state. You need ~14 H100s just to hold it.

For a 405B model: ~6.5 TB. You need ~80 H100s.

These numbers explain why frontier models are trained on clusters with hundreds to thousands of GPUs. **Memory drives the parallelism choice first.**

### 1.2 Training takes too long on one GPU (throughput-driven distribution)

Even when a model fits, training a frontier-quality model on a single GPU might take months or years. Throughput drives the second axis of parallelism.

Rough mental math: a state-of-the-art 70B model trained on ~15T tokens takes ~10^25 FLOPs. A single H100 does ~10^15 FLOPs/sec (peak FP16 with tensor cores). That's 10^10 seconds = ~300 years on one GPU. You need ~3000 GPUs to do it in a month.

### 1.3 The two reasons compose, not compete

In practice, you almost always need **both** memory parallelism and throughput parallelism. Frontier-scale training combines:

- **Memory parallelism** (TP, PP, FSDP) so the model fits.
- **Data parallelism** (DP) replicas on top, so each "logical" model is replicated across many groups, each processing different data.

That combination is sometimes called **3D parallelism** (DP × TP × PP). We'll build up to it.

---

## 2. The five core parallelism strategies

Five strategies sit at the heart of distributed training. They can be combined; almost every real frontier-scale system uses 2-3 of them simultaneously.

### 2.1 Data parallelism (DP)

**The idea.** Every worker holds a **full copy of the model**. Each worker processes a different shard of the global batch. After the backward pass, gradients are averaged across workers (an **all-reduce** operation) and applied.

```
   ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐
   │ GPU 0      │  │ GPU 1      │  │ GPU 2      │  │ GPU 3      │
   │ Full model │  │ Full model │  │ Full model │  │ Full model │
   │ batch[0:N] │  │ batch[N:2N]│  │ batch[2N:..│  │ batch[..]  │
   └─────┬──────┘  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘
         │               │               │               │
         └───────────┬───┴───────┬───────┴────────┬──────┘
                     ▼           ▼                ▼
                  all-reduce gradients (NCCL ring)
                     │
                     ▼
              each GPU applies averaged gradients
              (identical state on all GPUs)
```

**Properties:**
- Per-worker memory: full model + activations for its batch shard.
- Communication: one all-reduce per backward pass on gradients (size = full model gradients).
- Effective batch size = per-worker batch × N workers.
- Trivially scales until communication starts dominating compute.

**Pros:**
- Simple to implement; native in PyTorch (`DistributedDataParallel`), TF (`MirroredStrategy`).
- Linear throughput scaling for small/medium models.
- No code restructuring required — same model code, different launcher.

**Cons:**
- **Doesn't help with model memory.** Every replica still needs the full model. If the model didn't fit on one GPU, DP doesn't save you.
- **Optimizer-state duplication.** Each worker holds a copy of optimizer state, which can be 12N bytes (Adam). Massive memory waste at scale.
- **Communication scales with model size**, not batch size. For 70B+ models, all-reducing 140GB of gradients each step becomes the bottleneck.

**When to use.** The model fits on one GPU and you want more throughput. The default for models up to a few billion parameters.

### 2.2 Sharded data parallelism — ZeRO / FSDP

**The idea.** Data-parallel like DP, but **shard the optimizer state, gradients, and (optionally) parameters across workers**. Each worker is responsible for a slice of the state. Workers all-gather the parameters they need just before computing each layer, then release them.

This is the breakthrough that made very large model training tractable without full model parallelism. Introduced by DeepSpeed as **ZeRO (Zero Redundancy Optimizer)**, with three stages:

- **ZeRO-1:** shard optimizer state. Saves ~4× memory vs DP.
- **ZeRO-2:** also shard gradients. Saves ~8×.
- **ZeRO-3:** also shard parameters. Saves ~Nx where N is the world size — each GPU holds only 1/N of the parameters at rest.

PyTorch's **FSDP (Fully Sharded Data Parallel)** is roughly equivalent to ZeRO-3 and is the modern PyTorch-native implementation.

```
   ┌────────────────────────────────────────────────────────┐
   │  Layer 1: each GPU permanently holds 1/N of weights    │
   │           1/N of grads, 1/N of optimizer state         │
   │                                                        │
   │  Just before computing forward(layer1):                │
   │    all-gather: each GPU contributes its shard,         │
   │                everyone temporarily has full layer1    │
   │  Compute forward(layer1)                               │
   │  Free the gathered full copy; keep only own shard      │
   │                                                        │
   │  Same for layer2, layer3, ... (one all-gather each)    │
   │                                                        │
   │  Backward pass: similar all-gather per layer            │
   │  Reduce-scatter gradients: each GPU ends with its       │
   │    shard of averaged grads                              │
   │  Optimizer step: each GPU updates its shard of weights  │
   └────────────────────────────────────────────────────────┘
```

**Properties:**
- Per-worker memory: ~1/N of model state + activations.
- Communication: per-layer all-gather (forward + backward) and reduce-scatter on gradients. More volume than DP.
- Same compute pattern as DP — every worker computes the same operations, just different data.

**Pros:**
- Lets you train models that wouldn't fit on one GPU, without splitting compute itself across GPUs.
- Far simpler than full model parallelism (TP/PP) — no architectural restructuring.
- The default for "fit a big model with data parallelism" in modern PyTorch/DeepSpeed stacks.

**Cons:**
- **More communication** than vanilla DP. Network must be fast (NVLink + InfiniBand).
- **Activation memory not addressed** by ZeRO-3 alone — for very long sequences, activations can still exceed GPU memory.
- **Slightly slower per-step** than DP for the same effective state, due to extra all-gathers.

**When to use.** The model is too big for vanilla DP (so per-GPU optimizer state + grads + weights exceed memory) but doesn't need true model splitting. This is the right default for ~7B to ~100B parameter models on modern clusters.

### 2.3 Tensor parallelism (TP)

**The idea.** Split the weights of **each layer** across GPUs. Every GPU participates in **every** forward pass; they cooperate on each operation.

This is the Megatron-LM pattern (introduced by NVIDIA). Two flavors:

**Column-parallel.** Split a matmul's weight along its output dimension. Each GPU computes a slice of the output.

```
Original:  Y = X @ W,   W shape (hidden, hidden_out)

TP=4:      W = [W_0 | W_1 | W_2 | W_3]   (split along output)
           Each GPU i computes:  Y_i = X @ W_i
           Result: Y is sharded across GPUs along output dim
```

**Row-parallel.** Split along the input dimension. Each GPU computes a partial sum; all-reduce combines them.

```
Original:  Y = X @ W,   W shape (hidden_in, hidden_out)

TP=4:      W = [W_0]    (split along input)
               [W_1]
               [W_2]
               [W_3]
           Input must come pre-sharded: X = [X_0 | X_1 | X_2 | X_3]
           Each GPU i computes:  Y_i_partial = X_i @ W_i
           ALL-REDUCE across GPUs: Y = sum(Y_i_partial)
```

The Megatron trick: **pair column-parallel followed by row-parallel** so the output sharding of one matmul matches the input sharding of the next, avoiding extra communication between them. Per transformer layer this gives you **2 all-reduces total** (one in attention, one in MLP).

```
   Input X (replicated on all TP GPUs)
        │
        ▼
   Column-parallel matmul 1 → Y sharded across GPUs (no comm)
        │
        ▼
   Activation (elementwise, no comm)
        │
        ▼
   Row-parallel matmul 2 → ALL-REDUCE → output replicated again
```

**Properties:**
- Per-worker memory: 1/N of weights, 1/N of optimizer state, ~full activations (since each GPU sees full batch).
- Communication: 2 all-reduces per transformer layer (forward) + 2 more (backward).
- All-reduce volume per pass: ~(batch × seq × hidden × dtype_bytes), per layer.

**Pros:**
- Cuts per-GPU weight memory — essential for models too big for one GPU even with FSDP.
- Reduces per-request latency since work is split.
- Used in essentially every large LLM training stack.

**Cons:**
- **Tons of small all-reduces** per step. Latency-sensitive — must run over NVLink (intra-node), not network.
- Past TP=8, diminishing returns within a node; cross-node TP is impractical due to network latency.
- Requires the model code to be written for TP (or use a framework that handles it).

**When to use.** When the model is large enough that a single layer's weight matrix is bigger than what FSDP can comfortably handle, or when you want maximum throughput per GPU and have NVLink-connected GPUs available. Standard for LLMs ≥ 30B parameters.

### 2.4 Pipeline parallelism (PP)

**The idea.** Split the model **by layer** across GPUs. GPU 0 holds layers 1-10, GPU 1 holds 11-20, etc. A micro-batch flows through the pipeline: activations from GPU 0 go to GPU 1, etc.

```
        GPU 0           GPU 1           GPU 2           GPU 3
   ┌───────────┐   ┌───────────┐   ┌───────────┐   ┌───────────┐
   │ Layers    │   │ Layers    │   │ Layers    │   │ Layers    │
   │ 0-9       │   │ 10-19     │   │ 20-29     │   │ 30-39     │
   └─────┬─────┘   └─────┬─────┘   └─────┬─────┘   └─────┬─────┘
         │  activations  │  activations  │  activations  │
         └──────────────▶┴──────────────▶┴──────────────▶│
                                                          │
                                                          ▼
                                                       output
```

**The pipeline bubble problem.** Naive pipeline parallelism is awful — GPU 1 sits idle while GPU 0 does the first stage, then GPU 0 sits idle while GPU 1 does the second stage, etc. **GShard / GPipe** address this by splitting each batch into many **micro-batches** and pipelining them.

```
Time →
GPU 0:  [μ1] [μ2] [μ3] [μ4] [μ4-bw] [μ3-bw] [μ2-bw] [μ1-bw]
GPU 1:       [μ1] [μ2] [μ3] [μ4]    [μ4-bw] [μ3-bw] [μ2-bw] [μ1-bw]
GPU 2:            [μ1] [μ2] [μ3]    [μ4]    [μ4-bw] [μ3-bw] [μ2-bw] [μ1-bw]
GPU 3:                 [μ1] [μ2]    [μ3]    [μ4]    [μ4-bw] [μ3-bw] [μ2-bw] [μ1-bw]

bubble at start                                                bubble at end
```

The "bubble" (idle time at the pipeline's startup and drain) is the inefficiency. More micro-batches → smaller relative bubble. Modern pipeline schedules (**1F1B**, **interleaved 1F1B**) further reduce bubbles.

**Properties:**
- Per-worker memory: 1/N of weights + activations for the layers it holds.
- Communication: small — just activations between adjacent stages (one send/recv per micro-batch per stage).
- Sensitive to load balance — if one stage takes longer than others, the pipeline stalls.

**Pros:**
- **Lowest communication volume** of any model-parallel strategy. Works across nodes where bandwidth is lower.
- Memory-efficient — each GPU only stores its stage's weights and activations.
- Scales to many GPUs across many nodes.

**Cons:**
- **Pipeline bubbles** waste throughput, especially with few micro-batches.
- **Hard to load-balance** — different layers can have very different compute costs.
- **Hard to debug** — failures in stage 7 don't show up until micro-batches 1-6 have flowed through.
- **Less natural for non-uniform models** (sparse models, MoE, encoder-decoder).

**When to use.** When you need to split across nodes (cross-node bandwidth is too low for TP), or when total model size exceeds what TP+FSDP can handle within a node. Typically used as the *outer* axis of 3D parallelism for truly enormous models.

### 2.5 Expert parallelism (for MoE models)

**The idea.** Mixture-of-Experts (MoE) models (Mixtral, DeepSeek, GShard, Switch Transformer) have many "experts" per layer — typically dozens to hundreds. Each token activates only a few experts (top-K routing).

Expert parallelism **shards the experts across GPUs**. Each GPU holds a subset of experts. When a token is routed to its experts, it gets dispatched to the GPU holding those experts.

```
GPU 0: experts {0, 1, 2, ..., 15}
GPU 1: experts {16, 17, ..., 31}
GPU 2: experts {32, 33, ..., 47}
GPU 3: experts {48, 49, ..., 63}

A token routed to experts {3, 47}:
  → dispatched to GPU 0 (for expert 3) AND GPU 2 (for expert 47)
  → outputs combined back at the originating GPU
```

**Properties:**
- Per-worker memory: 1/N of experts (a large memory win for MoE models where experts are the bulk of params).
- Communication: **all-to-all** token dispatch + combine. Different pattern from all-reduce; can be the dominant communication cost.
- Load balance is critical — uneven token routing across experts causes severe stragglers.

**When to use.** Training or fine-tuning MoE models. Combined with TP (within node) and DP (across nodes) for frontier-scale MoE.

### 2.6 Sequence / context parallelism (SP / CP)

**The idea.** Split the sequence dimension across GPUs. Each GPU holds the full model but processes only a slice of the sequence length. Cross-GPU communication during attention.

Useful for very long context training (100K+ tokens) where activation memory for a single sequence exceeds one GPU. Emerging as common in 2024-2025 as context lengths grow.

---

## 3. Combining strategies — 3D parallelism

Frontier-scale training combines strategies in layers. The canonical pattern for a 70B+ LLM:

```
   Across multiple nodes: DATA PARALLELISM
   (each "DP rank" is a full replica processing different data)
        │
        ▼ within each DP rank:
   Across multiple nodes within a rank: PIPELINE PARALLELISM
   (each pipeline stage owns a contiguous slice of layers)
        │
        ▼ within each pipeline stage:
   Across multiple GPUs within a node: TENSOR PARALLELISM
   (each layer's weights sharded across NVLink-connected GPUs)
```

Concrete example: **Megatron-style training of a 175B model on 1024 H100s.**

- TP = 8 (within each 8-GPU node, over NVLink).
- PP = 16 (across 16 nodes per replica, over InfiniBand).
- DP = 8 (8 replicas of the entire pipelined model, each processing different data).
- Total = 8 × 16 × 8 = 1024 GPUs.

Each axis is chosen for what it's best at:
- **TP within node** because intra-node NVLink bandwidth is essential for all-reduce-heavy TP.
- **PP across nodes within replica** because PP's lower communication tolerates slower inter-node networking.
- **DP across replicas** for the natural throughput axis.

This is sometimes called **3D parallelism** (DP × TP × PP). Add ZeRO/FSDP for optimizer-state sharding on top of DP, and you get **ZeRO-DP × TP × PP**, which is what most production frontier training looks like.

---

## 4. Communication primitives — what NCCL does

You don't write these by hand — frameworks call them under the hood — but knowing them lets you reason about scaling.

### 4.1 The collective operations

- **All-reduce.** Every worker has a tensor; result on every worker is the sum (or other reduction). Used after backward pass to sum gradients across DP workers.
- **All-gather.** Every worker has a shard; result on every worker is the concatenated full tensor. Used in FSDP to materialize a layer's weights from per-worker shards.
- **Reduce-scatter.** Every worker has the full tensor; result is a sharded reduction. Each worker ends up with a slice of the sum.
- **Broadcast.** One worker has a tensor; all workers receive a copy. Used to distribute initial weights.
- **All-to-all.** Every worker sends a different slice to every other worker. Used in expert parallelism for token dispatch.
- **Send / receive.** Point-to-point between two workers. Used in pipeline parallelism for activation passing.

### 4.2 All-reduce in detail

All-reduce is the workhorse of DP. Two common algorithms:

**Ring all-reduce.** Workers arranged in a ring. Each worker sends to the next, receives from the previous. In `2(N-1)` steps, every worker has the full sum.
- Bandwidth-optimal — saturates network throughput.
- Latency scales with N (number of workers).

**Tree all-reduce.** Hierarchical. Faster latency for small messages.

NCCL uses ring at scale; for small messages it may switch to tree or hierarchical strategies.

The thing to remember: **all-reduce volume scales with the tensor size, not the number of workers.** A ring all-reduce of a 10 GB gradient is 10 GB regardless of whether you have 8 or 800 workers. Latency scales with N; bandwidth requirement scales with model size.

### 4.3 NCCL — what it is

**NCCL (NVIDIA Collective Communications Library)** implements these primitives over NVLink, NVSwitch, and InfiniBand. It picks the best topology and algorithm given the hardware. Modern training frameworks (PyTorch DDP/FSDP, Megatron-LM, DeepSpeed) all call NCCL under the hood.

When distributed training is slow or hangs, "NCCL" is usually in the error message or stack trace. Knowing it's the collective communication layer is half the debugging battle.

---

## 5. The hardware that shapes everything

The interconnect is the most important hardware choice you'll never see if you only look at GPU model names.

### 5.1 Memory and bandwidth hierarchy

| Tier | Bandwidth | Typical use |
|------|-----------|-------------|
| HBM (within one GPU) | 2-3 TB/s | Compute on local weights / activations |
| NVLink / NVSwitch (intra-node, 8 GPUs) | 600-900 GB/s | TP, intra-node all-reduce, expert parallelism |
| InfiniBand / EFA (inter-node) | ~50 GB/s (400 Gbps) | PP, cross-node DP, FSDP across nodes |
| Standard Ethernet (10/25 GbE) | ~3 GB/s | DP only at small scale; unusable for TP |

The numbers vary by hardware generation (H100/H200/B100 differ), but the *ratios* are stable: HBM is ~5× faster than NVLink, NVLink is ~10-20× faster than InfiniBand, InfiniBand is ~10-20× faster than standard Ethernet.

### 5.2 What this means for parallelism choice

- **TP must run over NVLink.** Per-layer all-reduces are latency-sensitive and high-volume. Cross-node TP is impractical.
- **PP can run over InfiniBand.** Only activations cross stages; that's much less than weights or gradients.
- **DP can run over slower networks.** All-reduce is large but happens once per step, not per layer.
- **FSDP needs InfiniBand minimum.** Per-layer all-gathers across many workers add up to a lot of bandwidth.

### 5.3 AWS instance families to know

- **p4d / p4de** — 8× A100 with NVSwitch, 400 Gbps EFA.
- **p5 / p5.48xlarge** — 8× H100 with NVSwitch, 3200 Gbps EFA.
- **p5e** — 8× H200 with NVSwitch, 3200 Gbps EFA.
- **trn1 / trn2** — Trainium, AWS's custom training chip; alternative to NVIDIA for steady workloads.

Frontier training on AWS typically uses **p5 clusters with EFA**, organized into placement groups for low-latency inter-node communication.

### 5.4 Storage for training

Training reads data and writes checkpoints. Both can be bottlenecks.

- **Data loading:** parallel workers read shards from S3 or FSx for Lustre. Need enough throughput to keep GPUs fed.
- **Checkpoint write:** every N steps, write multi-GB state to durable storage. Synchronous → blocks training. Async → risks losing recent progress.
- **FSx for Lustre** — parallel filesystem, much faster than S3 for training-time I/O. Standard for serious training clusters.

Underprovisioning storage is a common cause of "GPU sits at 30% utilization" — you're starving the GPUs of data.

---

## 6. Mixed precision and quantization in training

The arithmetic precision you train in is one of the highest-leverage knobs.

### 6.1 The precisions

- **FP32 (single precision).** 32-bit float. Original default; rarely used end-to-end now.
- **FP16 (half precision).** 16 bits. Narrow exponent range — risk of underflow/overflow.
- **BF16 (brain float).** 16 bits. Wider exponent range than FP16, less precision in mantissa. Much more numerically stable; the modern default for training on Ampere+.
- **FP8.** 8 bits, available on Hopper+ (H100). Two variants (E4M3 and E5M2) for different parts of the network. Emerging as the new default for very large training.
- **INT8 / INT4** — used in inference, occasionally for quantization-aware training, rarely for full training from scratch.

### 6.2 Mixed precision training

You don't pick one precision everywhere. The standard recipe:

- **Weights stored in FP32 as the "master copy."** Updated by the optimizer.
- **Forward and backward computation in FP16 or BF16** — faster matmuls, smaller activations.
- **Gradients accumulated in FP32** (or scaled in FP16 with loss scaling) to avoid underflow.
- **Optimizer state in FP32.**

PyTorch's `torch.cuda.amp.autocast` handles most of this automatically.

### 6.3 Loss scaling

In FP16, gradients can underflow (become zero) because of FP16's narrow exponent range. **Loss scaling** multiplies the loss by a large constant before backward, then divides gradients by the same constant after — keeping gradients in the representable range. Not needed with BF16 (its exponent range is similar to FP32).

### 6.4 Why this matters

- **2× memory savings** vs FP32 for activations, weights, gradients (the largest consumers).
- **2-4× throughput** on Tensor Cores, which prefer reduced precision.
- BF16 has effectively no accuracy cost for most architectures; FP16 sometimes does.

In an interview: **"What precision are you training in?"** "BF16 mixed-precision with FP32 master weights and optimizer state" is the right modern answer for most workloads.

---

## 7. Activation memory and how to manage it

Weights, gradients, and optimizer state are static. Activations are the *variable* memory cost, and they often dominate.

### 7.1 Why activations matter

During the forward pass, every layer's outputs (activations) must be stored so they can be used during the backward pass. For long sequences, deep models, or large batches, activations can be larger than weights.

Activation memory roughly: `batch × seq_len × hidden × num_layers × dtype_bytes`

For a 70B model with batch 4, seq 8192, hidden 8192, 80 layers, BF16: ~340 GB of activations. Even with FSDP sharding the model state, activations alone don't fit.

### 7.2 Activation checkpointing (gradient checkpointing)

**The trick:** during the forward pass, don't save all activations. Save only checkpoints (e.g., one per layer or every few layers). During backward, **recompute** the activations between checkpoints from the nearest saved one.

```
Without checkpointing:
   Forward:  store activations for every op
   Memory: O(layers × batch × seq × hidden)
   Compute: 1× forward + 1× backward

With checkpointing (one checkpoint per layer):
   Forward:  store only layer boundaries
   Memory: O(layers × batch × seq × hidden / N_chunks)
   Compute: 1× forward + 1× recompute + 1× backward
            = roughly 33% more compute
```

Standard tradeoff: ~30% more compute for major memory savings. Essentially mandatory for any large LLM training.

### 7.3 Activation memory + sequence parallelism

For very long contexts, even checkpointing isn't enough — a single sequence's activations exceed one GPU. **Sequence parallelism (SP)** in Megatron splits the sequence dimension across TP ranks during specific phases (LayerNorm, dropout, residual) where it can be done without extra communication.

### 7.4 FlashAttention — the activation magic

FlashAttention is a fused attention kernel that **never materializes the full attention matrix**. It computes attention in tiles, never storing the (seq × seq) intermediate. Massive memory savings, plus ~2-4× speedup. Standard in modern training stacks (FlashAttention-2 / 3 in 2024-2025).

---

## 8. Checkpointing and fault tolerance

Training jobs that run for weeks WILL be interrupted. Checkpointing is what lets them resume.

### 8.1 What to checkpoint

A full training checkpoint includes:
- Model weights.
- Optimizer state (for Adam: first and second moments).
- LR scheduler state.
- RNG state (for reproducibility).
- Training step / epoch counter.
- Data loader state (which samples have been seen).

Skipping any of these and "resuming" produces a model different from "what would have happened without interruption."

### 8.2 Sharded checkpoint formats

For frontier-scale models, the checkpoint itself is huge (often 1+ TB total). You can't pull it back through a single node:

- **Sharded checkpoints** — each rank writes its own shard in parallel.
- **Async checkpoints** — checkpoint write happens in background; training continues.
- **Tiered storage** — recent checkpoints on FSx (fast resume); older ones archived to S3.

### 8.3 Checkpoint cadence

- **Too frequent** — checkpointing tax eats throughput.
- **Too rare** — a crash loses hours of work.
- **Pragmatic:** every 1000-10000 steps, or every 10-30 minutes. Tune based on observed failure rate.

### 8.4 Fault tolerance at scale

A 1000-GPU cluster has a non-trivial probability of *some* GPU failing per hour. The training framework needs to handle:

- **Detection** — heartbeats / NCCL timeouts / process monitors.
- **Restart** — most training restarts from the last checkpoint with a fresh allocation.
- **Elastic training (TorchElastic)** — replace a failed worker without restarting the whole job.
- **Spare capacity** — provision N+K nodes; if a node fails, spin up a spare and resume.

For very long runs (weeks), expect to handle failures gracefully or you'll waste GPU-months.

### 8.5 Determinism vs throughput

Strict determinism (bit-identical re-runs) often costs 20-40% throughput on GPUs because some fast kernels are non-deterministic (atomic adds, certain reductions). Most production training accepts **statistical reproducibility** (same metrics within tolerance) and turns on `torch.use_deterministic_algorithms(True)` only when debugging or auditing.

---

## 9. Batch size, learning rate, and convergence

The math of distributed training has a coupling that's easy to miss: when you scale to more workers, your *effective* batch size grows, and that changes what learning rate you need.

### 9.1 The linear scaling rule (and where it breaks)

A common heuristic: **double the batch size → double the learning rate**. Works for moderate scaling.

Breaks at very large batch sizes:
- **Plateau effect** — beyond some critical batch size, further increases don't improve throughput per sample.
- **Generalization gap** — very large batches can converge to flatter minima with worse generalization.
- **Warmup needed** — large batches require LR warmup (start small, ramp up) to avoid divergence.

### 9.2 LAMB and similar optimizers

For very large batch training, plain Adam doesn't scale. **LAMB (Layer-wise Adaptive Moments)**, **LARS**, and other optimizers add per-layer adaptive learning rate scaling. Lets you train with batch sizes in the millions without divergence (this is how 100B+ models get trained in weeks rather than years).

### 9.3 The practical takeaway

**Distributed training isn't just "the same training on more GPUs."** Effective batch size, learning rate schedule, warmup, and optimizer all interact. A model that converges with DP=8 may diverge with DP=512 unless you tune these.

---

## 10. Profiling and observability

You're paying for GPU-time. Knowing where the time goes is the difference between $200K and $2M runs.

### 10.1 What to track

- **GPU utilization (SM %)** — should be 80%+ during steady-state training. Lower = bottleneck.
- **GPU memory** — peak and steady-state. Avoid OOM; also avoid leaving memory on the table.
- **Step time** — wall-clock per training step. Look for variance, not just average.
- **Communication time per step** — what fraction of step time is NCCL?
- **Data loading time** — are GPUs waiting for data?
- **Tokens/sec or samples/sec** — the headline throughput metric.
- **Loss / metrics over time** — the actual training signal.

### 10.2 The tools

- **PyTorch Profiler / TensorBoard.** Per-op breakdown; great for identifying bottlenecks within a single rank.
- **DCGM (Data Center GPU Manager).** Per-GPU metrics; export to Prometheus + Grafana.
- **NCCL debug logs.** When all-reduce is slow, NCCL can tell you why.
- **NVIDIA Nsight Systems / Compute.** Deep kernel-level profiling.
- **Cloud-native dashboards** (CloudWatch for AWS) — coarse-grained but always available.

### 10.3 Common bottlenecks and fixes

- **Low GPU util, high CPU util** → data loader bottleneck. More workers, prefetch, in-memory caching.
- **Low GPU util, high network util** → comm-bound. Larger batches per step, gradient compression, reorganize parallelism.
- **Step time variance** → stragglers (one slow GPU). Check hardware, check load balance, check network.
- **OOM mid-step** → activation memory exceeded; turn on checkpointing, reduce batch size, increase parallelism degree.

---

## 11. The training stack — what frameworks do what

| Framework | Role | Use when |
|-----------|------|----------|
| **PyTorch (eager + DDP)** | Base framework + simple DP | Small/medium models, research |
| **PyTorch FSDP** | Sharded data parallelism | Large models that need ZeRO-3 semantics, prefer PyTorch-native |
| **DeepSpeed** | ZeRO 1/2/3, PP, optimization tricks | When you want all the bells and whistles in one library |
| **Megatron-LM** | TP + PP for LLMs | Frontier-scale LLM training (NVIDIA-shaped stacks) |
| **Megatron-DeepSpeed** | Combines both | Many of the largest open-source LLMs were trained on this |
| **Accelerate (HuggingFace)** | Lightweight wrapper for DP/FSDP/DeepSpeed | Fine-tuning, smaller training jobs, ease of use |
| **TorchTitan** | Modern PyTorch-native LLM training | The 2024-2025 PyTorch answer to Megatron |
| **NeMo (NVIDIA)** | End-to-end LLM/speech/vision training | When you're all-in on the NVIDIA stack |
| **Ray Train** | Distributed training for arbitrary workloads | Heterogeneous orchestration; non-NVIDIA scenarios |

**Modern default for big LLM training:** PyTorch + FSDP + activation checkpointing + FlashAttention + BF16 mixed precision, often via TorchTitan or Megatron-DeepSpeed. For research/fine-tuning, HuggingFace Accelerate makes most of this transparent.

---

## 12. Common training failure modes (interview gold)

The failure modes that derail real training runs:

### 12.1 OOM (out of memory)

Most common failure. Causes:
- Batch size too large for the parallelism configuration.
- Activations exceed memory (need checkpointing).
- Memory fragmentation over time (less common with PyTorch's caching allocator).
- Forgot to disable gradient tracking somewhere (inference inside training loop).

Fix: profile, then either increase parallelism degree, reduce batch size, enable activation checkpointing, or change precision.

### 12.2 Hangs (NCCL timeouts)

The job stops making progress; eventually NCCL throws "collective operation timed out."

Causes:
- One worker stuck (network issue, hardware fault).
- Inconsistent code path — different ranks attempt different ops.
- Deadlock from misordered collectives.

Fix: enable NCCL debug, look for the rank that didn't reach the barrier, check hardware health.

### 12.3 Loss divergence (NaN/Inf)

Loss explodes or becomes NaN mid-training.

Causes:
- Learning rate too high (especially after scaling for large batches).
- FP16 numerical overflow (use BF16, or add loss scaling).
- Bad data sample (single example causes gradient explosion).
- Missing gradient clipping.

Fix: add gradient clipping, lower LR, switch to BF16, log per-batch loss to find the culprit.

### 12.4 Slow steps (low GPU utilization)

Training runs but throughput is bad.

Causes:
- Data loader can't keep up.
- Communication-bound (parallelism mismatched to hardware).
- Suboptimal kernels (need FlashAttention, fused ops).
- One slow GPU (straggler).

Fix: profile, identify which component is the bottleneck, attack it.

### 12.5 Reproducibility loss

Two runs with the same config produce different models.

Causes:
- Non-deterministic kernels (default GPU behavior).
- Different worker initialization order.
- Data loader sampling order changes.
- Different cluster topology assigning ranks differently.

Fix: pin everything, use deterministic algorithms (accept perf hit), checkpoint and resume rather than restart from scratch.

### 12.6 Slow ramp / poor scaling

Going from 8 to 64 GPUs doesn't get 8× speedup — gets 4× or less.

Causes:
- Communication scaling poorly.
- Effective batch size growing past critical batch size.
- Stragglers dominating step time as worker count grows.

Fix: reorganize parallelism (more TP, less DP?), use better optimizer (LAMB), measure where the time goes.

---

## 13. AWS reference architecture for distributed training

A representative AWS-native distributed training stack:

```
   Training data in S3 (parquet shards) + FSx for Lustre cache
        │
        ▼
   ┌─────────────────────────────────────────────────────┐
   │ p5.48xlarge cluster (e.g., 32 nodes × 8 H100 = 256) │
   │ - Connected via EFA (3200 Gbps inter-node)           │
   │ - NVSwitch intra-node                                │
   │ - Placement group for low cross-node latency         │
   │                                                      │
   │   3D parallelism config:                             │
   │   TP=8 (within node, NVSwitch)                       │
   │   PP=4 (across 4 nodes, EFA)                         │
   │   DP=8 (8 model replicas processing different data)  │
   │                                                      │
   │   Framework: TorchTitan / Megatron-DeepSpeed         │
   │   Precision: BF16 mixed                              │
   │   Activation checkpointing: on                       │
   │   FlashAttention-3                                   │
   └─────────────────────────┬────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
   ┌─────────┐         ┌─────────┐         ┌─────────┐
   │ Sharded │         │ Metrics │         │ Logs    │
   │ ckpts → │         │ → DCGM  │         │ → Cloud │
   │ FSx     │         │ → CW    │         │ Watch   │
   │ + S3    │         │ + Graf. │         │         │
   └─────────┘         └─────────┘         └─────────┘
        │
        ▼
   ┌─────────────────────────────────────────┐
   │ Periodic full checkpoint → S3            │
   │ Final model → SageMaker Model Registry   │
   └─────────────────────────────────────────┘
```

Orchestration around it:
- **SageMaker HyperPod** for the cluster itself — provisioned cluster with health monitoring, auto-recovery.
- **SageMaker Training Jobs** for self-contained smaller training (managed; spin up/down).
- **EKS + Kubeflow** for full control on Kubernetes.
- **AWS Batch** for simpler batch training.

This is the rough shape of a serious production training stack on AWS.

---

## 14. Tradeoffs and decisions you'll be asked about

### Pure DP vs FSDP vs FSDP+TP
- **Pure DP:** simplest; only viable when full model + state fit on one GPU.
- **FSDP:** the right default for fitting bigger models without restructuring code. Pay slight comm overhead.
- **FSDP + TP:** when even FSDP doesn't free enough per-GPU memory, or when you want lower per-step latency. More complex; needs Megatron-style code.

### Tensor parallelism degree
- TP=2, 4, 8 are the common choices.
- TP=8 is the typical max within a node (NVSwitch).
- Larger TP within a node hits diminishing returns due to all-reduce overhead.
- TP across nodes is almost always wrong unless network is exotic (e.g., NVLink interconnect across nodes, which exists but is rare).

### When to add pipeline parallelism
- Only when you've exhausted TP within a node and FSDP across nodes can't fit the model.
- PP adds operational complexity and pipeline bubbles.
- Rule of thumb: ≥100B params usually wants PP; below that you can usually avoid it.

### Checkpoint cadence
- Trade GPU-hours-saved-from-fewer-redos against GPU-hours-spent-checkpointing.
- For large models: every 30-60 min, sharded async writes.

### Spot vs on-demand training
- Spot is cheap but pre-empts → must have fault-tolerant training (TorchElastic + frequent checkpoints).
- For multi-week runs at frontier scale, on-demand or reserved is the standard.
- For research/fine-tuning, spot can cut costs 70%+ if your framework handles preemption.

### Buy vs rent (cluster ownership)
- Cloud (AWS/GCP/Azure): fast to start; expensive at sustained scale.
- On-prem clusters: cheap per GPU-hour at full utilization; high CapEx; ops overhead.
- Reserved capacity in cloud: middle ground.

---

## 15. Common interview questions

### Easier

**1. What's the difference between data parallelism and model parallelism?**

- **Data parallelism (DP):** every worker holds a full copy of the model; workers process different shards of the batch; gradients are averaged across workers each step. Scales throughput.
- **Model parallelism (broad term):** the model itself is split across workers. Includes **tensor parallelism** (each layer split across workers) and **pipeline parallelism** (different layers on different workers).

DP solves the throughput problem. Model parallelism solves the memory problem (the model is too big for one GPU). Real frontier training uses both.

**2. What is an all-reduce? Why do we need it?**

An all-reduce is a collective operation where every worker has a tensor, and after the operation every worker has the *sum* (or other reduction) of all workers' tensors. In data parallel training, after each backward pass, every worker has its own gradient; all-reduce sums them so every worker can apply the same averaged gradient and stay in sync.

The volume of an all-reduce equals the model's gradient size, not the number of workers — so it stays expensive even at scale. NCCL's ring algorithm is bandwidth-optimal for the message size.

**3. Why use BF16 instead of FP16 for training?**

BF16 has a wider exponent range than FP16 (8 bits vs 5), matching FP32's exponent range. This means it doesn't underflow or overflow the way FP16 does, and you don't need loss scaling. It does sacrifice some precision in the mantissa (7 bits vs 10), but for most deep learning training this doesn't materially affect convergence. BF16 is the modern default on Ampere and later GPUs.

**4. What does "activation checkpointing" do?**

During the forward pass, instead of storing every layer's activations for use in the backward pass, store only checkpoints (e.g., one per layer or every few layers). During the backward pass, recompute the activations between checkpoints from the nearest saved one. Trades ~30% more compute for major memory savings — essentially mandatory for large model training. Also called "gradient checkpointing."

**5. What is FSDP?**

**Fully Sharded Data Parallel (FSDP)** is PyTorch's implementation of sharded data parallelism — roughly equivalent to DeepSpeed's ZeRO-3. Each worker permanently holds only 1/N of the model's parameters, gradients, and optimizer state. Just before computing each layer's forward pass, an all-gather temporarily materializes the full layer's weights across workers; after the computation, the full copy is released. Backward pass works similarly with reduce-scatter for gradients. The result: each worker uses ~1/N the static memory of vanilla DP, at the cost of additional communication.

---

### Medium

**6. Explain 3D parallelism. Why is each axis sized the way it is?**

3D parallelism combines three orthogonal axes:

- **Tensor parallelism (TP)** — within a node, over NVLink. Each transformer layer's weights are sharded across GPUs that cooperate per forward pass. Sized to fit within a single node (typically TP=8) because the per-layer all-reduce is bandwidth-intensive and latency-sensitive — NVLink can handle it, inter-node networks usually can't.
- **Pipeline parallelism (PP)** — across nodes within a model replica. Different stages hold different layers. Only activations cross stages, so the lower inter-node bandwidth is acceptable. Sized to the number of nodes needed to fit the model.
- **Data parallelism (DP)** — across model replicas. Each replica processes different data; gradients all-reduced at the end of each step. Sized for throughput — more DP = more samples/sec.

Total GPUs = TP × PP × DP. A 175B model on 1024 H100s might use TP=8, PP=16, DP=8.

The sizing principle: **assign each parallelism axis to the layer of the hardware hierarchy that suits its communication needs.** TP gets the fastest (NVLink), PP gets the medium (InfiniBand), DP can tolerate the slowest (because all-reduce happens once per step, not per layer).

**7. Your training run is at 30% GPU utilization. Walk through your debugging.**

A funnel from cheap to expensive checks:

1. **Confirm the metric.** Look at GPU utilization (SM %), GPU memory utilization, and actual step time. "30% util" can mean different things.
2. **Is the data loader the bottleneck?** Look at CPU utilization and queue depth. If GPUs are waiting for data, increase data loader workers, enable prefetching, cache to FSx, or shard data more aggressively.
3. **Is it communication-bound?** Profile a step and look at NCCL time as a fraction of total. If 60%+ is comm, you're network-bound. Options: larger batch per step (amortize comm), gradient accumulation, reorganize parallelism.
4. **Are there stragglers?** Compare step time across ranks. If one is consistently slow, it might be on a weaker GPU, have thermal issues, or be on a different network path.
5. **Are you doing too much CPU work per step?** Tokenization, augmentation, logging — all add up.
6. **Is your effective batch size too small for the GPU?** Increase per-GPU batch size, or use larger model dimensions.
7. **Are kernels suboptimal?** FlashAttention vs default attention, fused vs unfused ops, compiled vs eager.
8. **Memory pressure causing fragmentation?** PyTorch's caching allocator usually handles this; very rarely the cause.

Most often: **data loading or communication.** Both are fixable with infrastructure changes, not model changes.

**8. How does FSDP differ from DDP?**

DDP (DistributedDataParallel) replicates the *entire* model on every worker. Each worker holds full weights, full gradients, full optimizer state. After backward, a single all-reduce averages gradients across workers; all workers apply the same update.

FSDP (Fully Sharded Data Parallel) shards weights, gradients, and optimizer state across workers. Each worker permanently holds 1/N of each. Before computing a layer's forward pass, workers do an all-gather to temporarily materialize the layer's full weights; after computing, the full copy is freed. Backward does the same plus a reduce-scatter for gradients.

The result: FSDP uses ~1/N the per-worker static memory of DDP, at the cost of more communication (per-layer all-gathers vs one all-reduce per step). DDP is fine when the model fits comfortably; FSDP is essential when it doesn't.

**9. Design a training run for a 70B-parameter LLM on 256 H100s. What parallelism would you use?**

Memory math: 70B params, BF16 mixed precision, Adam.
- Weights FP32 master: 280 GB
- Weights BF16 working: 140 GB
- Gradients BF16: 140 GB
- Adam state (m + v in FP32): 560 GB
- Total static state: ~1.1 TB
- Plus activations: hundreds of GB

256 H100s = 256 × 80 GB = 20.5 TB total HBM. Plenty of headroom in aggregate; the question is how to shape parallelism.

**Proposed configuration:**

- **TP = 8** within each 8-GPU node, over NVSwitch. Splits each layer's weights and KV across the node.
- **PP = 4** across 4 nodes per replica (32 GPUs per replica). Different stages own different layer ranges.
- **DP = 8** model replicas across the 256 GPUs.
- Total: 8 × 4 × 8 = 256. ✓

**Per-GPU memory after sharding:**
- Static state per GPU: ~1.1 TB / (TP × PP) ≈ 1.1 TB / 32 ≈ 35 GB.
- Leaves ~45 GB per GPU for activations + workspace.
- Activations checkpointed; FlashAttention to keep attention memory low.

**Effective batch size:**
- Per-GPU micro-batch: 4 (constrained by activation memory).
- Pipeline micro-batches per step: 16 (to amortize bubble).
- Global batch: 4 × 16 × DP = 4 × 16 × 8 = 512 sequences per step.

**Framework:** Megatron-DeepSpeed or TorchTitan with FSDP+TP+PP enabled.

**Storage:** training data shards on FSx for Lustre, sharded async checkpoints to S3 every ~30 min.

**Monitoring:** per-GPU SM utilization, step time variance across ranks, NCCL time per step, validation loss every N steps.

**10. What happens if one GPU fails halfway through a 2-week training run?**

Depends on framework and configuration:

**Worst case (no fault tolerance):** the NCCL collective hangs, the job dies, you lose work since the last checkpoint. Restart manually from checkpoint; if checkpoints are sharded properly, this is "wait for cluster to come back + resume from last good checkpoint."

**Better (TorchElastic / SageMaker HyperPod):** the framework detects the failure, marks the failed rank, optionally swaps in a spare node, and resumes from the last checkpoint with the new topology. Less manual intervention.

**Best (frequent checkpointing + spare capacity):** lose minutes of training, automatic recovery, the on-call engineer gets an alert but doesn't have to act.

**Operational practices:**
- Checkpoint every 15-60 min. Sharded, async.
- Run with N+K capacity (some spare nodes).
- Health monitoring on every node (GPU temperature, ECC errors, network).
- Automated restart from latest checkpoint.
- Idempotent training script — same checkpoint + same data shard ordering produces same result.

For 2-week runs, you should *expect* multiple failures. Plan for them.

**11. What's the difference between ZeRO-1, ZeRO-2, and ZeRO-3?**

All three are stages of DeepSpeed's Zero Redundancy Optimizer — sharded data parallelism with increasing granularity:

- **ZeRO-1:** shards the **optimizer state** across workers. Each worker still holds full weights and gradients, but only its slice of the optimizer state. ~4× memory savings (because optimizer state is the largest component for Adam).
- **ZeRO-2:** also shards **gradients**. Each worker holds full weights but only its slice of grads and optimizer state. ~8× memory savings.
- **ZeRO-3:** also shards **parameters**. Each worker holds only its slice of weights, grads, and optimizer state. Parameters are gathered just-in-time per layer for forward/backward. ~N× memory savings where N is the world size.

PyTorch's FSDP is roughly equivalent to ZeRO-3. The more aggressive the sharding, the more communication you pay; ZeRO-3 has the highest comm cost but the most memory savings.

**12. How do you decide between adding more GPUs (more DP) vs more parallelism within the model (TP/PP)?**

Two different problems:

- **More DP** → more throughput, no per-GPU memory benefit. Use when each GPU has memory headroom and you just want to process more data per step.
- **More TP/PP** → memory benefit (fits bigger models), some throughput benefit per GPU (less work each). Use when per-GPU memory is the constraint.

Practical decision:
- **Can each GPU hold the model + optimizer state + activations?** If yes, you only need DP.
- **No?** Add FSDP first (cheap memory win). If still not enough, add TP within node. If still not enough, add PP across nodes.
- **Throughput per dollar** flattens once communication dominates. Past that point, more GPUs don't buy more throughput — they buy you the ability to fit a bigger model or larger batch.

The wrong move: cranking DP to thousands when your model could fit with TP=8 and DP=128. You spend on communication you didn't need.

---

### Harder

**13. Design a fault-tolerant training pipeline for a 30-day training run that uses spot instances.**

Spot adds the constraint that any node can be preempted with ~2 minutes notice. The system must absorb this without losing more than a checkpoint's worth of work.

**Architecture:**

- **TorchElastic or SageMaker HyperPod** as the resilient runtime — handles node loss / replacement.
- **Sharded async checkpoints every 15 minutes** to FSx + every hour to S3 (durable).
- **N+K spare capacity** — request 110% of needed nodes; if some are preempted, the rest carry on.
- **Preemption handler** — when a spot interruption notice arrives, the node finishes its current step, flushes its checkpoint shard, and exits cleanly. Framework reshuffles ranks.
- **Health monitoring + auto-restart** — if a node dies abruptly (no notice), the cluster detects it, marks the rank failed, swaps in a spare, restarts from the last full checkpoint.
- **Data loader state in checkpoint** — so resumed training doesn't reshuffle and re-see the same samples.
- **Idempotent training step** — same checkpoint + same data + same hyperparams → same model.

**Risk mitigation:**
- **Multi-AZ spot pools** — preemptions usually hit one AZ at a time.
- **Mix of spot and on-demand** for the most critical nodes (e.g., rank 0 always on-demand for stability).
- **Validation runs throughout** — don't discover at hour 700 that the model is broken because of a sneaky preemption-related bug.
- **Long-term checkpoints to S3 Glacier** for catastrophic recovery (entire cluster lost).

**Cost vs reliability tradeoff:** spot can cut training cost by 60-70%, but adds engineering overhead. For experimental / fine-tuning runs the tradeoff is great; for frontier-scale single runs where time-to-completion matters more than cost, on-demand or reserved is more common.

**14. Your training loss is exploding to NaN at step 5000 of a 50000-step run. Walk me through diagnosing it.**

**Step 1: Isolate the failure.**
- What was the loss at step 4999? Was it spiking up before NaN, or sudden?
- Was it a single layer's output that went NaN, or the loss itself?
- Is it reproducible — does restarting from a step-4000 checkpoint reach NaN at the same step?

**Step 2: Common causes, in order of likelihood:**

- **Learning rate too high** (especially after warmup completes). Solution: lower LR, longer warmup, gradient clipping (e.g., max norm 1.0).
- **Bad data sample** at a specific batch. Some sequences have unusual length, repeated tokens, encoding errors, or unexpected characters. Solution: log per-batch loss; identify the offending batch; inspect samples.
- **Numerical overflow in FP16.** Less common with BF16. Solution: switch to BF16 if not already; for FP16, ensure loss scaling is enabled and active.
- **Initialization bug.** Some initialization schemes can produce activations that grow over many layers. Solution: check initialization; consider scaled init.
- **Optimizer state instability.** Rare but possible: Adam's second moment can become very small, producing huge updates. Solution: epsilon to prevent division near zero, or switch to AdamW.
- **Attention mask bug.** Wrong masking can cause softmax(-inf) → NaN propagation. Solution: log attention weights; verify mask shape and values.
- **Mixed-precision incompatibility.** Some custom ops don't handle BF16/FP16 gracefully. Solution: cast critical operations to FP32 inside autocast.

**Step 3: Add defensive measures and resume:**
- Gradient clipping (`clip_grad_norm_`).
- Loss scaling check (if using FP16).
- Per-batch loss logging with batch IDs so you can find culprits.
- "NaN detector" hook that halts and dumps state when NaN is first detected in any tensor.

**Step 4: Decide whether to restart, hot-fix, or resume:**
- If a one-off data issue: skip the bad batch, resume from step 4999.
- If a systemic issue (LR, init): fix the config, restart (possibly from earlier checkpoint where divergence hadn't taken hold).
- Always document what happened — for the postmortem and to prevent recurrence.

**15. You're scaling from 64 to 512 GPUs and throughput per GPU drops by 40%. Why might that happen?**

Several plausible causes; usually it's a mix:

- **Effective batch size grew past the critical batch size.** Larger batches don't reduce step count proportionally. You're computing redundantly. Fix: use a more sophisticated optimizer (LAMB) or smaller per-GPU micro-batch.
- **Communication-to-compute ratio worsened.** All-reduce volume grows with model size, not GPU count, but latency grows with GPU count. With more workers, the comm phase takes longer relative to compute. Fix: gradient accumulation, smaller frequency of all-reduce, mixed precision for grads.
- **Stragglers become more impactful.** With 512 GPUs, the probability of *some* GPU being slow on any step is much higher than with 64. Fix: hardware health checks, dynamic load balancing, retiring slow nodes.
- **Network topology mismatch.** If nodes aren't in the same placement group / network locality, cross-rack hops dominate. Fix: use AWS placement groups; verify EFA is active; check that NCCL is selecting the right interface.
- **Sub-optimal parallelism organization.** If you used 64-GPU config and just scaled DP to 512, you may now be communication-bound when TP/PP would have been more appropriate. Fix: redesign parallelism for the new scale.
- **Storage I/O bottleneck.** 8× more workers reading data — your data layer may not have scaled with you. Fix: more S3 prefixes, more FSx throughput, better data sharding.
- **Initialization / warmup overhead** spread across more workers can dominate at scale during early steps; check whether the regression is steady-state or just startup.

The wrong move: assume it's "just normal scaling overhead." Profile to find which factor is actually responsible; each has a different fix.

**16. Design training infrastructure for a team that runs many small training jobs (5-50 GPUs each) per day rather than one giant frontier-scale job.**

Different optimization point. Frontier training is one job, weeks long, cost-amortized over scale. Small-frequent training is many jobs, hours each, cost-amortized over throughput of *jobs*.

**Architecture priorities:**

- **Fast job startup.** Pre-built container images cached on instance AMIs; weights / datasets pre-staged on FSx. Goal: from job submission to first training step in <2 min.
- **Right-sized compute.** A pool of varied instance types (g5, p4d, p5) rather than only the biggest. Many small jobs can run cheaply on g5; reserve p5 for the few that need it.
- **Auto-scaling with spot.** Burst capacity via spot; baseline on-demand. Use Karpenter or similar to dynamically provision.
- **Shared experiment tracker** (MLflow, W&B) — every job logs to one place. Researchers can search and compare without setting up tracking per job.
- **Templated training jobs** — common pipelines as templates (fine-tune, distill, eval). Researchers parameterize, don't reimplement.
- **Job queue with fair scheduling** — many users, finite GPUs. Prevent one user from hogging the cluster.
- **Cost attribution per user/team** — visibility prevents waste; recharge if budgets are formal.
- **Checkpoint storage with TTL** — small training jobs produce many checkpoints; auto-clean old ones.
- **Shared dataset cache** — common datasets (ImageNet, C4, etc.) mounted once, used many times.

**Compute platform options:**
- **SageMaker Training Jobs** for managed simplicity — perfect for this pattern.
- **EKS with Kubeflow / Karpenter** for full control if the team is K8s-comfortable.
- **AWS Batch** for simpler batch-style jobs.
- **Ray** if heterogeneous workloads (training + RL + tuning).

**Operational discipline:**
- **Self-service onboarding** — researchers shouldn't need ops help to launch a job.
- **Documented patterns** — "fine-tune Llama-3-8B" is a one-page recipe.
- **GPU monitoring** — kill jobs sitting at 5% utilization (likely broken or misconfigured).
- **Quotas** — per user / team / project.

The principle: **small-job platforms optimize for throughput-of-experiments, not throughput-of-FLOPs**. Time spent waiting for jobs, time spent setting up jobs, time spent analyzing results — these dominate over per-job efficiency.

**17. You need to fine-tune a 70B model on 8 H100s. What techniques would you use, and what's the limit?**

70B in BF16 ≈ 140 GB weights. Plus gradients (~140 GB), optimizer state (~560 GB for Adam) — total ~840 GB static, no activations. 8 × 80 GB = 640 GB. **Standard full fine-tuning will not fit.**

**Techniques to apply, in order of leverage:**

1. **LoRA / QLoRA (parameter-efficient fine-tuning).** Don't update the full model; train small low-rank adapters (~0.1-1% of params). Frozen base weights can stay in INT4 (QLoRA), adapters in BF16. **This is the standard answer.** Fits comfortably on 8 H100s for a 70B model.
2. **Full FT with FSDP (ZeRO-3) + activation checkpointing + 8-bit Adam:** if you really need full FT, shard everything, use 8-bit optimizer (bitsandbytes), checkpoint activations. Tight but doable on 8 H100s for a 70B model.
3. **Mixed precision BF16 throughout**, gradient accumulation to compensate for small per-GPU batch.
4. **FlashAttention** for activation memory and speed.
5. **Pipeline parallelism** as a last resort if memory still doesn't fit. Adds bubble overhead; usually not worth it for fine-tuning if LoRA is on the table.

**Practical recommendation:** start with LoRA or QLoRA. Full FT of a 70B model on 8 H100s is technically possible but operationally painful. LoRA matches or exceeds quality for most fine-tuning use cases, trains in a fraction of the time, and produces a small adapter you can serve cheaply alongside the base model (see Block 4 multi-tenant adapter serving).

**The limit:** if you're fine-tuning a model where every parameter must be updated (true full FT, e.g., to materially change the base model's behavior) and you don't want the engineering cost of FSDP+checkpointing+8bit-Adam, you're at the edge of what 8 H100s can do. Anything bigger than ~100B will require more hardware.

---

## 16. Exercises

### Exercise A (15 min) — Memory budget for a training run

Pick a model size (e.g., 13B) and a target hardware (e.g., 4× A100 80GB). Compute:
- Static memory required (weights + grads + Adam state) in FP32, in BF16, in BF16 with FSDP.
- Activation memory estimate for batch size 8, seq len 4096.
- Will it fit? If not, what techniques (FSDP / checkpointing / smaller batch / TP) make it fit?
- What would the per-step throughput look like with the chosen configuration?

### Exercise B (10 min) — Parallelism sizing

You have a 30B-parameter LLM and a cluster of 128 H100s (16 nodes × 8 GPUs). Propose a parallelism configuration. For each axis (TP, PP, DP), justify the value you chose given the hardware. What's the effective per-step batch size? What's the bottleneck likely to be?

### Exercise C (15 min) — Debug a training regression

Your nightly training job's throughput dropped 30% yesterday. Sketch your investigation:
- What metrics do you look at first?
- What's your list of hypotheses, in order?
- How do you distinguish data-loader regression from communication regression from algorithm regression?
- What's your fallback plan if you can't fix it in one day?

---

## 17. Recap — the spine of Block 2

- **Two reasons to distribute:** memory (model doesn't fit) and throughput (single GPU too slow). Real systems combine both.
- **Five parallelism strategies:** DP (replicate), FSDP/ZeRO (shard state), TP (shard within layers), PP (shard across layers), expert parallelism (for MoE).
- **3D parallelism** combines DP × TP × PP for frontier scale. Assignment principle: TP within node (NVLink), PP across nodes (InfiniBand), DP for throughput.
- **All-reduce** is the workhorse collective; NCCL is the library. Communication volume scales with model size, latency with worker count.
- **Hardware hierarchy drives parallelism choice** — HBM > NVLink > InfiniBand > Ethernet by orders of magnitude. Match the parallelism axis to the appropriate hardware tier.
- **BF16 mixed precision + activation checkpointing + FlashAttention** are the modern defaults — without them, big-model training doesn't fit.
- **Fault tolerance is mandatory** at frontier scale — long runs *will* fail; sharded async checkpointing and elastic restart handle it.
- **Critical batch size + LR scaling** mean distributed training isn't just "the same training, more GPUs" — at scale you need optimizers like LAMB and careful warmup.
- **Profiling is non-negotiable.** GPU utilization < 80% means something is wrong; usually data loader, communication, or a straggler.
- The single most important interview-level distinction: **memory parallelism solves a fitting problem, throughput parallelism solves a time problem.** They are orthogonal and both are usually needed.

---

**Next:** [Block 3 — Model Registry, Artifacts & Lineage](03_model_registry.md)
