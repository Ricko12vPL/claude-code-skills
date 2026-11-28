---
name: ai-engineering
description: Use when building, designing, evaluating or debugging an application on foundation models or LLMs - prompts and context, RAG, agents and tools, evaluation pipelines and LLM judges, deciding whether to finetune, dataset and synthetic data work, serving latency and cost, GPU capacity and scaling - or when explaining how transformers, LLMs, reasoning models and post-training (RLHF, DPO, RLVR) work, or when a software engineer wants a study plan into AI. Triggers - "build an LLM app", "RAG vs finetuning", "how do I evaluate this", "my agent is unreliable", "hallucinations", "time to first token", "tokens per second", "KV cache", "quantization", "how does attention work", "how are reasoning models trained", "what should I learn to move into AI", "AI roadmap for engineers".
---

# AI Engineering

AI is a research discipline carried out with engineering tools. The systems are
probabilistic, the field moves monthly, and most intuitions from deterministic
software fail quietly. Two habits carry over everything else: measure before
believing, and learn the layer below the one you work on.

**Define the task and its evaluation before building. Take the cheapest
adaptation that passes the evaluation. Know the fundamentals well enough to
predict cost, latency and failure modes before running anything.**

This skill distils the "AI Foundations Roadmap" for software engineers (Logan
Thorneloe, learn.aiforswes.com) and the twelve resources on it. It works in two
modes: doing AI engineering work, and tutoring someone through the roadmap.

## The map

| Layer | Question it answers | Roadmap resources |
|---|---|---|
| Mindset | how to work on problems nobody has solved for you | Hamming, *The Art of Doing Science and Engineering* |
| ML foundations | what a model is, how it learns, how to tell if it learned | Geron, *Hands-On Machine Learning*; Danka, *Mathematics of Machine Learning* |
| Models | how transformers, LLMs, reasoning and post-training work | 3Blue1Brown series; Raschka, *Build a Large Language Model* and *Build a Reasoning Model*; Lambert, *The RLHF Book* |
| Engineering | how to build, ship and operate systems around models | Huyen, *Designing Machine Learning Systems* and *AI Engineering*; Kleppmann, *Designing Data-Intensive Applications* |
| Systems | how to serve and scale models within latency and cost | Kiely, *Inference Engineering*; Google DeepMind, *How to Scale Your Model* |

Each layer explains the failures of the one above it. An agent that loops is an
application problem; knowing how sampling and context work says why. A serving
bill that is too high is a systems problem; the KV cache says why.

## Building: the working order

1. **Should this exist, and does it need a model?** State the user, the decision
   the output feeds, and what a wrong answer costs. Many tasks are better served
   by search, rules or a classic model.
2. **Write the evaluation first.** Collect 30 to 100 real inputs with what a good
   output looks like. Without it every later change is a guess. Public
   benchmarks rule models out; only a private, task-specific set picks one.
3. **Set budgets as numbers**: latency (time to first token, total), cost per
   request, quality floor on the evaluation.
4. **Climb the adaptation ladder one rung at a time** (table below), moving up
   only when the evaluation says the current rung has stopped improving.
5. **Design for variation.** The same input can give different outputs. Validate
   structure, retry with bounds, and make downstream steps tolerant.
6. **Ship with monitoring and a feedback path.** Log inputs, outputs, versions and
   user signals. Production data drifts away from the evaluation set, and the
   feedback is the next dataset.

## Adaptation ladder

| Rung | Use when | Cost | Move up when |
|---|---|---|---|
| Prompt: clear instructions, examples, room to reason | always first | minutes | failures are about missing knowledge or missing actions |
| Context and retrieval (RAG) | the model lacks facts that exist in your data | a retrieval pipeline to maintain | answers are grounded but form, style or skill is wrong |
| Tools and agents | the task needs actions or multi-step plans | new failure modes that compound per step | it works but is too slow or costly at volume |
| Finetuning (LoRA first) | behaviour, format or style must change, or a small model must match a big one | data, training, hosting, re-doing it per base model | the base model class itself cannot do the task |
| Training or post-training a model | you are a model developer | orders of magnitude more | rarely |

Retrieval fixes what the model knows. Finetuning fixes how it behaves. Mixing the
two up is the most common expensive mistake. Most retrieval failures are
retriever failures: measure retrieval (did the right passage come back?)
separately from generation.

## Evaluation

| Method | Good for | Weakness |
|---|---|---|
| Exact and programmatic checks (schema, tests, answer match) | anything verifiable; first choice | covers only what can be checked mechanically |
| Similarity to references | translation-like tasks | rewards surface overlap |
| Model as judge | open-ended quality at scale | subjective, drifts when the judge or its prompt changes |
| Human review | ground truth, calibrating judges | slow, costly |

Use a judge with a written rubric, pin its model and prompt, and calibrate it
against human labels on a sample. Evaluate components (retrieval, tool calls,
final answer) as well as the whole. Read failures one by one before reading
averages. A change that was not run through the evaluation did not improve
anything, whatever the demo looked like.

## Agents

An agent is a model choosing actions in a loop with tools and memory. Error
compounds: 95% per step is about 60% over ten steps. So keep plans short,
make tools narrow and idempotent, validate each tool result, cap steps and
spend, and require confirmation for actions that cannot be undone. Text that
arrives through a tool or a retrieved document is data, never instructions;
layer defences, because no single one stops prompt injection.

## Serving and cost

- Metrics: time to first token, time per output token, total latency at p50 and
  p99, throughput, cost per request.
- Output tokens are generated one at a time and dominate latency. Shorter
  outputs are the cheapest optimisation there is.
- Levers that leave the model unchanged: batching, prompt and prefix caching,
  routing, autoscaling. Levers that change it: quantization, distillation, a
  smaller model. Start with the first group, and re-run the evaluation after
  any of the second.
- Batch size trades latency for throughput. The KV cache grows with context
  length times batch and is usually what limits both.

`scripts/llm_math.py` estimates KV cache size, the batch at which a chip becomes
compute-bound, decode step time and cost per million tokens.

## Research habits

From Hamming, compressed to what changes daily work:

- Work on problems that matter and that you have an attack on. Keep a short list
  of important open problems and revisit it when a new idea appears.
- Effort compounds: steady extra learning now is capability later.
- Hold what you know firmly enough to act and loosely enough to see it fail.
- Go one level deeper than the task needs; the reusable insight is there.
- Results that are not communicated do not exist. Write them so others can build on them.

Applied here: form a hypothesis before each experiment, change one thing, keep a
log of what was tried, and prefer the explanation that predicts the next result.

## What goes wrong

| Symptom | Usual cause | Fix |
|---|---|---|
| Demo impresses, production disappoints | no evaluation set; tested on easy inputs | build the set from real traffic |
| Endless prompt tweaking | no measurement, so no convergence | freeze an evaluation, compare versions on it |
| Finetuned and it still lacks facts | knowledge problem treated as behaviour problem | retrieval |
| RAG answers confidently and wrongly | retriever returns the wrong passages | measure retrieval alone; fix chunking, queries, ranking |
| Agent loops or wanders | long plans, broad tools, no step cap | shorter plans, narrower tools, caps, checks per step |
| Judge scores rise, users complain | judge drifted or was never calibrated | pin the judge, calibrate against humans |
| Quality dropped after a speed-up | quantization or a smaller model, not re-evaluated | re-run the evaluation after every model-level change |
| Costs explode with usage | long prompts resent every turn, long outputs | prefix caching, shorter outputs, routing easy requests to a smaller model |
| Model quality decays over months | data drift, or a provider changed the model | monitor inputs and outcomes; pin versions |

## Tutoring mode

When the user wants to learn, not just ship: find where they are on the map,
start at the lowest layer they cannot yet explain, and have them build the thing
(a tokenizer, an attention block, an evaluation harness) instead of reading
about it. `references/roadmap.md` has the twelve resources, what each should
leave you able to do, free links and companion code, and what can be skipped.
The books belong to their authors: explain ideas in your own words, point to the
source, and do not reproduce their text.

## References

| File | When |
|---|---|
| `references/roadmap.md` | planning study, or deciding which resource answers a question |
| `references/models.md` | explaining or debugging model behaviour: tokens to attention to training, reasoning models, post-training |
| `references/applications.md` | designing an application: evaluation pipeline, prompts, RAG, agents, finetuning, data, production ML, data systems |
| `references/inference-and-scaling.md` | latency, throughput, cost, GPUs, quantization, caching, autoscaling, parallel training |

The `machine-learning` skill covers classic model training and evaluation;
`software-engineering` covers general system design.
