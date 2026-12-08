"""The loop: ask the model, run the tools it asks for, give it the results, and stop for a stated reason.

Every run ends with exactly one stop reason:

  done        the model answered without asking for a tool
  steps       the step limit was reached
  budget      the token or dollar budget was spent; checked after every response
  time        the wall-clock limit passed
  max_tokens  the model's answer was cut off at its output limit
  refusal     the model declined
  error       the model could not be reached; the message says why

A step is one request to the model. All tool calls a response asks for run in the order given, and their results go
back together in one user turn, as the Messages API expects. Nothing is retried silently: a failed tool is a
result the model reads, a failed request is an error the caller reads.
"""
import time
from . import model as models

STOPS = ("done", "steps", "budget", "time", "max_tokens", "refusal", "error")


class Limits:
    def __init__(self, steps=30, tokens=None, dollars=None, seconds=None):
        self.steps, self.tokens, self.dollars, self.seconds = steps, tokens, dollars, seconds


class Result:
    def __init__(self, stop, text, messages, steps, usage, dollars, detail=""):
        self.stop, self.text, self.messages, self.steps, self.usage, self.dollars, self.detail = stop, text, messages, steps, usage, dollars, detail

    def summary(self):
        return {"stop": self.stop, "steps": self.steps, "usage": self.usage,
                "dollars": None if self.dollars is None else round(self.dollars, 4), "detail": self.detail}


def final_text(content):
    return "\n".join(block.get("text", "") for block in content if block.get("type") == "text").strip()


def run(task, model, registry, system, limits=None, price=None, events=None, messages=None, clock=time.monotonic):
    """Run one task to a stop. `messages` continues an earlier conversation; the task is added as a user turn."""
    limits, events = limits or Limits(), events or (lambda kind, data: None)
    messages = list(messages or []) + [{"role": "user", "content": task}]
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    dollars, started, text = (0.0 if price else None), clock(), ""

    def stop(reason, detail=""):
        events("run_end", {"stop": reason, "steps": step, "usage": usage, "dollars": dollars, "detail": detail})
        return Result(reason, text, messages, step, usage, dollars, detail)

    step = 0
    events("run_start", {"task": task[:200], "tools": list(registry.tools)})
    while True:
        if step >= limits.steps:
            return stop("steps", "%d requests to the model" % step)
        if limits.seconds is not None and clock() - started > limits.seconds:
            return stop("time", "more than %d seconds" % limits.seconds)
        step += 1
        try:
            response = model.complete(system, messages, registry.specs())
        except models.ModelError as error:
            return stop("error", str(error))
        content = response.get("content") or []
        messages.append({"role": "assistant", "content": content})
        for key in usage:
            usage[key] += int((response.get("usage") or {}).get(key) or 0)
        if price:
            dollars += models.cost(response.get("usage") or {}, price)
        text = final_text(content) or text
        reason = response.get("stop_reason")
        events("model_response", {"step": step, "stop_reason": reason, "usage": response.get("usage")})
        calls = [block for block in content if block.get("type") == "tool_use"]
        if limits.tokens is not None and usage["input_tokens"] + usage["output_tokens"] > limits.tokens:
            return stop("budget", "%d tokens used, the limit is %d" % (usage["input_tokens"] + usage["output_tokens"], limits.tokens))
        if limits.dollars is not None and dollars is not None and dollars > limits.dollars:
            return stop("budget", "%.4f USD spent, the limit is %.2f" % (dollars, limits.dollars))
        if reason == "max_tokens":
            return stop("max_tokens", "the answer was cut off at the output limit")
        if reason == "refusal":
            return stop("refusal")
        if not calls:
            return stop("done")
        messages.append({"role": "user", "content": [registry.call(block) for block in calls]})
