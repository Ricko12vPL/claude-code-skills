"""Talking to the model: the Messages API over plain HTTPS, and recorded conversations for tests without a network.

A model here is anything with `complete(system, messages, tools) -> dict`, where the dict has the shape of a Messages
API response: `content` (a list of blocks), `stop_reason` and `usage`. Three kinds exist:

  Messages      the real API, with retries on overload and rate limits
  Recorder      wraps another model and appends every exchange to a cassette (JSON Lines)
  Replay        answers from a cassette, and fails loudly if the loop asks something the recording did not

A cassette entry holds a digest of the request next to the response. Replay compares digests, so a change in the
system prompt, the tool schemas or the order of messages shows up as a test failure naming the step, not as a
quietly different conversation.
"""
import email.utils, hashlib, http.client, json, os, time, urllib.error, urllib.request

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-opus-5-5"
RETRY_STATUS = {408, 429, 500, 502, 503, 504, 529}

# USD per million tokens, from the Claude pricing page (Opus 5.5: input 4, output 20, cache read 0.20, 5-minute
# cache write 5). Other models are priced with --price-in and --price-out on the command line.
PRICES = {"claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0}}


class ModelError(Exception):
    """The model could not be reached or refused the request; the message says which and why."""


class ReplayMismatch(Exception):
    """The loop sent a request the cassette did not record."""


def cost(usage, price):
    """USD for one response's usage at a price table, or None when no price is known."""
    if not price:
        return None
    count = lambda key: usage.get(key) or 0   # the API sends null for a cache count it has nothing for
    return (count("input_tokens") * price["input"] + count("output_tokens") * price["output"]
            + count("cache_read_input_tokens") * price.get("cache_read", price["input"])
            + count("cache_creation_input_tokens") * price.get("cache_write", price["input"])) / 1_000_000


def portable(text, places):
    """Text with machine-specific paths replaced by their names, longest first, so a cassette recorded in one
    checkout replays in another: {"{PROJECT}": "/tmp/x", "{SCRIPTS}": "/home/me/..."}."""
    for name, path in sorted((places or {}).items(), key=lambda item: -len(item[1])):
        text = text.replace(json.dumps(path)[1:-1], name)   # as the path is written inside JSON text
        text = text.replace(path, name)
    return text


def local(value, places):
    """The reverse of portable(), applied to a recorded response before the loop sees it."""
    text = json.dumps(value, ensure_ascii=False)
    for name, path in (places or {}).items():
        text = text.replace(name, json.dumps(path)[1:-1])
    return json.loads(text)


def digest(system, messages, tools, places=None):
    """A stable fingerprint of what was asked: system prompt, every message, and each tool's name and schema."""
    shape = {"system": system, "messages": messages,
             "tools": [{"name": t["name"], "input_schema": t["input_schema"]} for t in tools]}
    text = portable(json.dumps(shape, sort_keys=True, ensure_ascii=False), places)
    return hashlib.sha256(text.encode()).hexdigest()


class Messages:
    """The Messages API. The key comes from ANTHROPIC_API_KEY unless given; nothing is sent until complete()."""

    def __init__(self, model=DEFAULT_MODEL, api_key=None, max_tokens=8000, url=API_URL, timeout=300, retries=4,
                 sleep=time.sleep):
        self.model, self.max_tokens, self.url, self.timeout, self.retries, self.sleep = model, max_tokens, url, timeout, retries, sleep
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")

    def complete(self, system, messages, tools):
        if not self.api_key:
            raise ModelError("no API key: set ANTHROPIC_API_KEY, or replay a recorded run with --replay")
        body = json.dumps({"model": self.model, "max_tokens": self.max_tokens, "system": system,
                           "messages": messages, "tools": tools}).encode()
        headers = {"content-type": "application/json", "x-api-key": self.api_key, "anthropic-version": API_VERSION}
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                    raw = reply.read()
                try:
                    answer = json.loads(raw)
                except ValueError:
                    raise ModelError("the API answered with something that is not JSON: %r" % raw[:200])
                if not isinstance(answer, dict):
                    raise ModelError("the API answered with JSON that is not a response object")
                return answer
            except urllib.error.HTTPError as error:
                try:
                    text = error.read().decode("utf-8", "replace")[:500]
                except (OSError, http.client.HTTPException):   # a cut-off or broken error body
                    text = "(the error body could not be read)"
                if error.code not in RETRY_STATUS or attempt == self.retries:
                    raise ModelError("the API answered %d: %s" % (error.code, text))
                wait = error.headers.get("retry-after")
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as error:
                if attempt == self.retries:
                    raise ModelError("the API could not be reached: %s" % error)
                wait = None
            self.sleep(retry_delay(wait, attempt))
        raise ModelError("unreachable")   # the loop above always returns or raises


def retry_delay(wait, attempt, now=time.time):
    """Seconds to wait before retrying: the server's retry-after, in seconds or as an HTTP date, kept between 0 and 60,
    or a doubling wait when it gives none that can be read."""
    if wait:
        try:
            return max(0.0, min(60.0, float(wait)))
        except ValueError:
            try:
                return max(0.0, min(60.0, email.utils.parsedate_to_datetime(wait).timestamp() - now()))
            except (TypeError, ValueError):
                pass
    return min(60.0, 2.0 ** attempt)


class Recorder:
    """Passes each request to another model and appends the exchange to a cassette."""

    def __init__(self, inner, path, places=None):
        self.inner, self.path, self.places = inner, path, places
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def complete(self, system, messages, tools):
        response = self.inner.complete(system, messages, tools)
        entry = json.dumps({"request": digest(system, messages, tools, self.places), "step": len(messages),
                            "response": response}, ensure_ascii=False)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(portable(entry, self.places) + "\n")
        return response


class Replay:
    """Answers from a cassette in order. A request that differs from the recorded one raises ReplayMismatch."""

    def __init__(self, path, places=None):
        self.path, self.places = path, places
        with open(path, encoding="utf-8") as fh:
            self.entries = [json.loads(line) for line in fh if line.strip()]
        self.position = 0

    def complete(self, system, messages, tools):
        if self.position >= len(self.entries):
            raise ReplayMismatch("%s: the loop asked a question number %d, the recording has %d"
                                 % (os.path.basename(self.path), self.position + 1, len(self.entries)))
        entry = self.entries[self.position]
        if entry["request"] != digest(system, messages, tools, self.places):
            raise ReplayMismatch("%s: request %d differs from the recording (%d messages now, %d then); re-record if "
                                 "the change is intended" % (os.path.basename(self.path), self.position + 1,
                                                             len(messages), entry.get("step", -1)))
        self.position += 1
        return local(entry["response"], self.places)

    def finished(self):
        return self.position == len(self.entries)


class Scripted:
    """A model that answers from a list, for writing a conversation by hand. Each item is a response dict, or a
    function of the messages so far that returns one."""

    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def complete(self, system, messages, tools):
        self.calls.append({"system": system, "messages": json.loads(json.dumps(messages)), "tools": [t["name"] for t in tools]})
        if not self.responses:
            raise ModelError("the script has no more responses")
        nxt = self.responses.pop(0)
        return nxt(messages) if callable(nxt) else nxt


def text(content, usage=None, stop="end_turn"):
    """A response with one text block."""
    return {"content": [{"type": "text", "text": content}], "stop_reason": stop,
            "usage": usage or {"input_tokens": 1000, "output_tokens": 200}}


def call(name, arguments, ident="toolu_1", say=None, usage=None):
    """A response that asks for one tool."""
    blocks = ([{"type": "text", "text": say}] if say else []) + [{"type": "tool_use", "id": ident, "name": name, "input": arguments}]
    return {"content": blocks, "stop_reason": "tool_use", "usage": usage or {"input_tokens": 1000, "output_tokens": 100}}
