# How the models work

Enough of the mechanism to predict behaviour. Drawn from the model layer of the
roadmap: 3Blue1Brown's series, Raschka's two from-scratch books, Lambert's RLHF book.

Contents: text to tokens to output, training stages, what this explains,
reasoning models, post-training.

## From text to output

| Stage | What happens | Consequence for you |
|---|---|---|
| Tokenization | text is split into subword tokens (byte pair encoding) | cost and limits are in tokens; rare words, numbers and non-English text use more |
| Embedding | each token id becomes a vector, plus position information | the model has no notion of characters or exact counts |
| Attention | each position mixes in information from earlier positions, weighted by learned relevance | anything in context can influence anything later, including instructions hidden in documents |
| Stacked blocks | attention plus feed-forward layers, repeated tens of times | depth composes simple pattern matches into behaviour |
| Output | a probability for every possible next token | the model always produces something; fluency is not evidence |
| Sampling | one token is drawn (temperature, top-p) and appended; repeat | outputs vary run to run; lower temperature narrows but does not make it deterministic or correct |

Generation is one token at a time, each step re-reading the whole context.
That single fact explains why output length drives latency and why the KV cache
exists (see `inference-and-scaling.md`).

## Training stages

| Stage | Data | Produces |
|---|---|---|
| Pretraining | very large unlabeled text, predict the next token | a base model that continues text |
| Instruction finetuning | prompt and response pairs | a model that answers instead of continuing |
| Preference tuning (RLHF, DPO and relatives) | comparisons or ratings of outputs | a model shaped toward preferred behaviour |
| Task finetuning (often LoRA) | your examples | a specialist; LoRA trains small added matrices and leaves the base frozen |

Building a small GPT yourself (tokenizer, multi-head attention, the training
loop, loading pretrained weights, a classification head, instruction tuning) is
the fastest way to make all of the above concrete.

## What this explains

- **Hallucination**: the objective is a plausible continuation. Grounding
  (retrieval, tools) and verification are system-level fixes.
- **Prompt sensitivity**: the prompt is the only input. Small wording changes
  move the distribution, which is why evaluation sets matter.
- **Context limits and "lost in the middle"**: attention is spread over
  everything supplied. More context is not free; relevant context is.
- **Knowledge cutoff**: weights are frozen at training time.
- **Prompt injection**: instructions and data share one channel.

## Reasoning models

A reasoning model produces intermediate work before the answer. Two families of
technique make that work better.

| When | Technique | Trade |
|---|---|---|
| Inference time | step-by-step prompting | more output tokens, more latency |
| Inference time | self-consistency: sample several answers, take the majority | cost scales with the number of samples |
| Inference time | best-of-N with a scorer or verifier | needs a reliable scorer |
| Inference time | self-refinement: critique and revise | can talk itself out of a right answer; cap the rounds |
| Training time | reinforcement learning with verifiable rewards (policy-gradient methods such as GRPO) on problems whose answers can be checked | needs a checker; rewards can be gamed |
| Training time | distillation from a stronger model's reasoning traces | the student inherits the teacher's errors |

Inference-time scaling buys accuracy with tokens. Decide per request whether it
is worth it; many requests do not need reasoning at all. Evaluate with
programmatic verifiers where the task has checkable answers (math, code), and
measure accuracy against tokens spent, not accuracy alone.

## Post-training

How a base model becomes an assistant. The canonical recipe, in order:

1. **Instruction finetuning** on prompt-response pairs.
2. **Preference data**: people (or models) compare outputs.
3. **Reward model** trained on those comparisons to score outputs.
4. **Policy optimisation**: update the model toward higher reward, with a
   penalty that keeps it close to the starting model.
5. **Direct alignment** methods such as DPO skip the separate reward model and
   learn from preferences directly.
6. **Synthetic data and distillation** scale the above with model-generated data.
7. **Evaluation** throughout, because optimisation finds whatever the reward
   actually measures.

The failure to watch for is over-optimisation: the model learns the reward
model's quirks (flattery, verbosity, hedging) instead of the intent. The same
thing happens in miniature whenever a model is tuned against an LLM judge, so
keep a held-out check the tuning never sees.

As an application builder you rarely run this pipeline. Knowing it tells you
why assistants refuse, hedge or agree too readily, and why behaviour changes
between model versions with no change in your code.
