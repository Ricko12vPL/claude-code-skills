# The AI Foundations Roadmap

Source: Logan Thorneloe, learn.aiforswes.com and github.com/loganthorneloe/logans-guide.
The roadmap assumes programming experience and says to skip around as needed.
Its two stated beliefs: AI is at root a research discipline, and continued
learning matters as much here as anywhere in software.

Contents: the twelve resources, a study method, paths by goal.

## The twelve resources

"After it you can" is the test of whether the resource did its job.

| # | Resource | Why it is on the list | After it you can | Free material |
|---|---|---|---|---|
| 1 | Hamming, *The Art of Doing Science and Engineering* (optional) | sets the research mindset | choose problems deliberately and explain your method | essay version "You and Your Research" |
| 2 | Geron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* | hands-on ML from the bottom up, one end-to-end project | train, validate and debug a model on real data | code: ageron/handson-mlp |
| 3 | Danka, *Mathematics of Machine Learning* | linear algebra, probability, calculus, optimisation; most engineers skip it and it matters more each year | read a paper's method section and derive a gradient | code: cosmic-cortex/mathematics-of-machine-learning-book |
| 4 | 3Blue1Brown, neural networks and transformers series | visual intuition for networks and attention | draw what an attention layer does | free videos |
| 5 | Raschka, *Build a Large Language Model (From Scratch)* | makes every LLM component concrete | implement tokenizer, attention, GPT, pretraining, finetuning | code: rasbt/LLMs-from-scratch |
| 6 | Raschka, *Build a Reasoning Model (From Scratch)* | reasoning models drive current applications | add inference-time scaling, RL with verifiable rewards and distillation to a base model, and evaluate it | code: rasbt/reasoning-from-scratch |
| 7 | Lambert, *The RLHF Book* | post-training turns a base model into an assistant | explain instruction tuning, reward models, RL and direct alignment | rlhfbook.com, code: natolambert/rlhf-book |
| 8 | Huyen, *Designing Machine Learning Systems* | production ML differs from software because data shifts | design the loop from data to monitoring | summaries: chiphuyen/dmls-book |
| 9 | Huyen, *AI Engineering* | the application layer on foundation models | plan, evaluate and ship an LLM application | summaries: chiphuyen/aie-book |
| 10 | Kleppmann, *Designing Data-Intensive Applications* | AI systems are data systems | reason about storage, replication, consistency, streams | none |
| 11 | Kiely, *Inference Engineering* | serving balances latency, reliability and cost | size, optimise and operate model serving | full text at baseten.co/inference-engineering |
| 12 | Google DeepMind, *How to Scale Your Model* | training at scale is a systems problem | predict whether a workload is compute-, memory- or communication-bound | jax-ml.github.io/scaling-book |

Support the authors: buy the books you use.

## Study method

- Build, do not only read. For 2, 5 and 6 type the code, then change it and
  predict the result before running.
- Keep a list of things you cannot yet explain. It is the study plan.
- Alternate depth and breadth: one from-scratch build, then one systems book.
- Teach it back in writing. Gaps show up in the first paragraph.
- One resource at a time to completion beats five at 20%.

## Paths by goal

| Goal | Order | Can skip at first |
|---|---|---|
| Ship LLM features at work | 9, 4, 8, 11, then 5 | 3, 6, 7, 12 |
| Understand models deeply | 2, 3, 4, 5, 6, 7 | 10, 11 |
| ML platform or infrastructure | 8, 10, 11, 12, then 5 | 6, 7 |
| Move toward research | 1, 3, 2, 5, 6, 7, 12 | 10 |
| Lead a team building with AI | 9, 8, 1, then 11 for cost intuition | 3, 6, 12 |

Whatever the path, do resource 4 early: an hour of visual intuition makes every
later chapter cheaper.
