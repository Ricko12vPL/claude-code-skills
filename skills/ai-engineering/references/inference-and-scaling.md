# Inference and scaling

The systems layer of the roadmap: Kiely's *Inference Engineering* and Google
DeepMind's *How to Scale Your Model*. Hardware numbers below are the ones those
sources quote; check current vendor figures before a purchasing decision.

Contents: what to measure, why decoding is slow, rooflines, optimisation levers,
production serving, scaling training.

## What to measure

| Metric | Meaning | Driven by |
|---|---|---|
| Time to first token | wait before output starts | queueing, prompt length (prefill), cold starts |
| Time per output token | streaming speed | model size, batch size, memory bandwidth |
| Total latency | first token plus output tokens times time per token | output length above all |
| Throughput | tokens or requests per second per replica | batch size |
| Cost per request | replica cost divided by throughput, plus idle capacity | utilisation |

Report percentiles (p50, p95, p99), not means, and measure under realistic
concurrency. A benchmark at batch size one says little about production.

Before optimising anything, fix the use case: latency and cost budgets, expected
traffic shape, and which model passes the quality bar. Optimising a model that
is too big or not good enough is wasted work.

## Why decoding is slow

Serving has two phases. Prefill reads the whole prompt in parallel and behaves
like training: the hardware stays busy. Generation then emits one token per
forward pass, and each pass must read the weights and the cached keys and values
of every earlier token.

The KV cache avoids recomputing the prefix. Its size per sequence is

```
2 x bytes per value x head dimension x KV heads x layers x sequence length
```

For a 13-billion-parameter model with an 8k context in 16-bit precision that is
about 6.7 GB per sequence, so a modest batch holds more cache than weights.
Generation is therefore limited by memory bandwidth, not arithmetic: step time
is roughly bytes read divided by bandwidth.

## Rooflines

A simple model that predicts most performance questions.

```
compute time   = FLOPs / chip FLOPs per second
transfer time  = bytes moved / bandwidth
total time     between max(compute, transfer) and their sum
```

Arithmetic intensity is FLOPs per byte moved. An operation is compute-bound when
its intensity exceeds the chip's (peak FLOPs per second divided by memory
bandwidth), and otherwise wastes arithmetic while waiting for data.

For a linear layer the intensity is about the number of tokens in the batch.
With the quoted figures the crossover is near 240 tokens per replica on a TPU
v5e and near 300 on an H100; storing weights in 8 bits halves it. Below that
batch the chip is memory-bound and adding requests is nearly free; above it,
throughput stops improving and latency rises.

Across chips the same reasoning uses network bandwidth, and communication, not
arithmetic, often decides how far a workload scales.

## Optimisation levers

| Lever | Effect | Watch |
|---|---|---|
| Shorter outputs, smaller prompts | less work, always | none; do this first |
| Continuous batching | new requests join as others finish; higher utilisation | tail latency at high load |
| Prefix (prompt) caching | reuses the KV cache for a shared prompt start | cache-aware routing; stable prefixes |
| Quantization (16-bit to 8-bit and below) | less memory traffic, more batch per chip | quality; re-run the evaluation |
| Speculative decoding | a small draft model proposes tokens, the large one verifies several per pass | helps only when acceptance is high and spare compute exists |
| Attention variants (grouped-query and similar) | smaller KV cache | fixed by the model you chose |
| Paged or ragged KV storage | no memory spent on padding | engine support |
| Disaggregated serving | prefill and generation on separate pools | KV cache transfer between them |
| Distillation or a smaller model | large gains | a different model; full re-evaluation |

Use an inference engine (vLLM, SGLang, TensorRT-LLM and similar) instead of a
training framework's generate loop; most of these levers are built in. Engines
and their defaults change quickly, so read the current documentation and
benchmark on your own traffic.

## Production serving

- Package model, engine and configuration into one versioned container.
- Autoscale on a signal tied to the latency target (queue depth, concurrency),
  keep enough warm replicas for the cold start you cannot hide (weights are
  large and loading takes minutes), and scale to zero only where the first
  request can wait.
- Treat capacity across regions and providers as one pool; GPUs are the scarce
  resource and outages are regional.
- Roll out with zero downtime and a rollback: new replicas up and healthy
  before old ones drain.
- Observe time to first token, tokens per second, queue time, errors and GPU
  utilisation per model version.
- Client side: stream, set timeouts, retry idempotently, and use asynchronous
  jobs for long generations.
- Know the unit economics: cost per million tokens at realistic utilisation,
  against the API price for the same quality.

## Scaling training

Training large models is a systems problem as much as a modelling one. Four ways
to split work across chips:

| Strategy | Splits | Limited by |
|---|---|---|
| Data parallelism | the batch | memory: every chip holds the full model |
| Tensor (model) parallelism | each layer's matrices | communication inside every layer |
| Pipeline parallelism | layers into stages | idle time between stages |
| Expert parallelism | experts of a mixture-of-experts model | routing balance |

Memory can also be traded for time: sharding optimiser state and parameters,
recomputing activations instead of storing them, accumulating gradients over
smaller batches. The goal is strong scaling, where doubling the chips doubles
the throughput. It holds until communication becomes the bottleneck, and the
roofline arithmetic above tells you where that is before you rent the cluster.

A research result bought with a large loss of hardware efficiency may not be a
real gain once cost is counted.
