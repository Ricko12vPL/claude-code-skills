"""The loop: ask the model, run the tools it asks for, give it the results, and stop for a stated reason.

Every run ends with exactly one stop reason:

  done        the model answered without asking for a tool
  steps       the step limit was reached
  budget      the token or dollar budget was spent; checked after every response that asks for a tool, so a
              finished answer that crosses the budget still counts as done
  time        the wall-clock limit passed
  max_tokens  the model's answer was cut off at its output limit
  refusal     the model declined
  error       the model could not be reached; the message says why

A step is one request to the model. All tool calls a response asks for run in the order given, and their results go
back together in one user turn, as the Messages API expects. A run that stops with calls still pending answers each
of them with an error result saying it did not run, so the conversation it returns can be continued. Nothing is
retried silently: a failed tool is a result the model reads, a failed request is an error the caller reads.

The time limit is checked between steps: a tool call already running finishes first, up to its own timeout.
"""
import threading, time
from . import model as models

STOPS = ("done", "steps", "budget", "time", "max_tokens", "refusal", "error")


class Limits:
    def __init__(self, steps=30, tokens=None, dollars=None, seconds=None):
        self.steps, self.tokens, self.dollars, self.seconds = steps, tokens, dollars, seconds


class Budget:
    """Tokens and dollars spent by several loops together, such as the roles of one review: each loop adds what it
    spends, and every loop stops once the total is over the shared limit."""

    def __init__(self, tokens=None, dollars=None):
        self.tokens, self.dollars, self.spent_tokens, self.spent_dollars = tokens, dollars, 0, 0.0
        self.lock = threading.Lock()

    def add(self, tokens, dollars):
        with self.lock:
            self.spent_tokens += tokens
            self.spent_dollars += dollars or 0.0

    def over(self):
        with self.lock:
            if self.tokens is not None and self.spent_tokens > self.tokens:
                return "%d tokens used in all, the limit is %d" % (self.spent_tokens, self.tokens)
            if self.dollars is not None and self.spent_dollars > self.dollars:
                return "%.4f USD spent in all, the limit is %.2f" % (self.spent_dollars, self.dollars)
            return None


class Result:
    def __init__(self, stop, text, messages, steps, usage, dollars, detail=""):
        self.stop, self.text, self.messages, self.steps, self.usage, self.dollars, self.detail = stop, text, messages, steps, usage, dollars, detail

    def summary(self):
        return {"stop": self.stop, "steps": self.steps, "usage": self.usage,
                "dollars": None if self.dollars is None else round(self.dollars, 4), "detail": self.detail}


def final_text(content):
    return "\n".join(block.get("text", "") for block in content if block.get("type") == "text").strip()


def run(task, model, registry, system, limits=None, price=None, events=None, messages=None, clock=time.monotonic, budget=None):
    """Run one task to a stop. `messages` continues an earlier conversation; the task is added as a user turn.
    `budget` is a Budget shared with other loops, checked as well as this loop's own limits."""
    limits, events = limits or Limits(), events or (lambda kind, data: None)
    messages = list(messages or []) + [{"role": "user", "content": task}]
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    dollars, started, text = (0.0 if price else None), clock(), ""

    def stop(reason, detail="", pending=()):
        if pending:   # every tool_use needs its tool_result, or the conversation cannot be sent again
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": block.get("id"), "is_error": True,
                 "content": "not run: the loop stopped (%s)" % reason} for block in pending]})
        events("run_end", {"stop": reason, "steps": step, "usage": usage, "dollars": dollars, "detail": detail})
        return Result(reason, text, messages, step, usage, dollars, detail)

    step = 0
    events("run_start", {"task": task[:200], "tools": list(registry.tools)})
    while True:
        if step >= limits.steps:
            return stop("steps", "%d requests to the model" % step)
        if limits.seconds is not None and clock() - started > limits.seconds:
            return stop("time", "more than %d seconds" % limits.seconds)
        if budget and budget.over():   # another loop of the same review spent what was left
            return stop("budget", budget.over())
        step += 1
        try:
            response = model.complete(system, messages, registry.specs())
        except models.ModelError as error:
            return stop("error", str(error))
        content = [block for block in (response.get("content") or []) if isinstance(block, dict)]
        if content:   # an empty assistant turn is not kept: the API refuses one when the conversation is sent again
            messages.append({"role": "assistant", "content": content})
        spent = response.get("usage") or {}
        for key in usage:
            usage[key] += int(spent.get(key) or 0)
        cost = models.cost(spent, price) if price else None
        if price:
            dollars += cost
        if budget:
            budget.add(int(spent.get("input_tokens") or 0) + int(spent.get("output_tokens") or 0), cost)
        text = final_text(content) or text
        reason = response.get("stop_reason")
        events("model_response", {"step": step, "stop_reason": reason, "usage": spent})
        calls = [block for block in content if block.get("type") == "tool_use"]
        if reason == "max_tokens":
            return stop("max_tokens", "the answer was cut off at the output limit", calls)
        if reason == "refusal":
            return stop("refusal", "", calls)
        if not calls:
            return stop("done")
        if limits.tokens is not None and usage["input_tokens"] + usage["output_tokens"] > limits.tokens:
            return stop("budget", "%d tokens used, the limit is %d" % (usage["input_tokens"] + usage["output_tokens"], limits.tokens), calls)
        if limits.dollars is not None and dollars is not None and dollars > limits.dollars:
            return stop("budget", "%.4f USD spent, the limit is %.2f" % (dollars, limits.dollars), calls)
        if budget and budget.over():
            return stop("budget", budget.over(), calls)
        messages.append({"role": "user", "content": [registry.call(block) for block in calls]})
