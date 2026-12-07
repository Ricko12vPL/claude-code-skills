# Building applications on models

The engineering layer of the roadmap: Huyen's *AI Engineering* and *Designing
Machine Learning Systems*, and Kleppmann's *Designing Data-Intensive Applications*.

Contents: planning, evaluation pipeline, prompts, retrieval, agents, finetuning
decision, dataset engineering, production ML, data systems, feedback.

## Planning

- Start from the business goal and translate it into something measurable. A
  model metric that does not move the goal is not the objective.
- Decide build versus API: an API is faster to start and someone else's roadmap;
  self-hosting buys control, privacy and unit cost at volume, and costs an
  inference team.
- Expect a real system to mix classic ML models, foundation models, retrieval and
  plain code. Use each where it is the cheapest thing that works.

## Evaluation pipeline

1. Collect real inputs, including the ugly ones. Slice by the cases that matter.
2. Write criteria a second person could apply. Vague criteria give noisy scores.
3. Automate what can be checked exactly; use a judge model with a rubric for the
   rest; keep a human-labelled sample to calibrate the judge.
4. Version the dataset, the prompts, the judge and the model. A score without
   those four is not reproducible.
5. Run it on every change, in CI where possible. Track cost and latency beside
   quality.

Model choice: use public benchmarks to drop weak candidates, then your own set
to choose. Benchmarks leak into training data and reward what they measure.

## Prompts

- State the task, the audience, the format and what to do when unsure. Give
  examples of good outputs. Put long documents before the question.
- Ask for reasoning when the task needs it, and for structure (JSON with a
  schema) when a program consumes the output.
- Keep prompts in version control with the evaluation results that justified them.
- Defensive prompting: models follow instructions wherever they appear. Separate
  trusted instructions from untrusted content, restrict tools and data by least
  privilege, filter inputs and outputs, and assume some attacks get through.

## Retrieval

| Step | Decision | Check |
|---|---|---|
| Chunking | size and overlap that keep an answer in one chunk | can a person answer from the chunk alone? |
| Indexing | keyword (BM25), embeddings, or both | hybrid usually wins; measure |
| Query | rewrite, expand or decompose the user question | recall of the right passage in the top k |
| Ranking | a reranker over the candidates | precision at the few passages actually sent |
| Generation | answer only from supplied passages, cite them | faithfulness to the passages |

Evaluate retrieval on its own (recall@k against known-relevant passages). When
the right passage was not retrieved, no prompt will fix the answer.

## Agents

- Tools: narrow, well-named, documented with examples, returning errors the model
  can act on. Fewer, better tools beat many overlapping ones.
- Planning: prefer a fixed workflow where the steps are known; reserve open-ended
  loops for tasks that need them.
- Memory: decide what persists, summarise what does not fit, and treat stored
  text as data.
- Safeguards: step and spend caps, validation of each tool result, human
  approval for irreversible actions, full traces for debugging.
- Evaluate trajectories (right tools, right order, no wasted steps) as well as
  final answers.

## When to finetune

Finetune when prompting and retrieval have plateaued on the evaluation and the
remaining failures are about behaviour: format adherence, style, a narrow skill,
or matching a large model's quality with a small one for cost and latency.

Do not finetune to add facts that change, to fix a problem you have not
measured, or before there is an evaluation set. Budget for the ongoing cost:
data upkeep, retraining on each new base model, hosting. Start with a
parameter-efficient method such as LoRA.

## Dataset engineering

- Quality, coverage and quantity, in that order. A few hundred excellent examples
  often beat tens of thousands of noisy ones.
- Write annotation guidelines first; inconsistent labels cap everything.
- Synthetic data is useful and must be evaluated like any other data; filter it,
  and keep real examples in the test set.
- Plot quality against dataset size on a subsample. A flat curve means more of
  the same data will not help.
- Deduplicate, and keep test examples out of training in every form, including
  near-duplicates and paraphrases.

## Production ML

| Concern | What to do |
|---|---|
| Data distribution shift (inputs, labels or the relationship between them) | monitor input and prediction distributions and delayed outcomes; alert on change, investigate before retraining |
| Training-serving skew | one feature implementation for both; split by time before any statistic is computed |
| Degenerate feedback loops | a system trained on its own outputs narrows; keep some exploration and outside signal |
| Online versus batch prediction | online for freshness, batch when latency allows and cost matters |
| Updating | set the retraining cadence by how fast the data moves; test in production with shadow traffic, canaries or A/B |
| Experiment tracking | version data, code, configuration and results automatically |

Deployment is where the work starts, not where it ends.

## Data systems

What to take from the data-systems literature when designing the plumbing:

- Choose storage by access pattern: transactional rows, analytical columns,
  documents, logs, vectors.
- Replication gives availability and read scale and introduces lag; know which
  reads may be stale.
- Partitioning gives write scale and makes cross-partition queries and
  transactions expensive.
- Be explicit about consistency guarantees, and design for retries: at-least-once
  delivery plus idempotent handlers.
- Derived data (indexes, embeddings, caches, feature tables) must be rebuildable
  from the system of record. An embedding index is a cache of a model's view of
  your data and goes stale when either changes.
- Batch and stream are two ends of one spectrum; an append-only log makes both
  possible and makes history replayable.

## Feedback

Explicit signals (ratings, edits) are sparse and precise; implicit ones
(retries, abandonment, copy, regenerate) are plentiful and noisy. Log both with
enough context to turn them into evaluation cases and training data. That loop,
more than any model choice, is what makes the product better over time.
