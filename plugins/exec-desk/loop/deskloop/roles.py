"""The board loop on the own harness: roles as subagents with isolated context, a memo contract, and the board.

Each role runs its own loop, with its own messages, and sees only what the desk gives it: the framed question and
the operator's facts. It never sees another role's memo. Its system prompt is the body of the role's agent file
(agents/<role>.md), the same text Claude Code gives that agent, so both harnesses run the same roles.

A memo must follow the fixed format in references/roles/_shared.md. One that does not is sent back once, in the
same conversation, with the problems named. If the second answer still does not fit, the memo is kept, marked
invalid and reported; the review goes on with the memos that do fit, and the board is told which role failed.
"""
import concurrent.futures, os, re
from . import loop as loops, gate as gates, tools as toolbox

PLUGIN = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROLES = ("ceo", "coo", "cfo", "cto")
FIELDS = ("ROLE", "POSITION", "CONFIDENCE", "EXPECTED OUTCOME", "REVERSIBLE", "REASONS", "RISKS", "DATA MISSING",
          "WHAT WOULD CHANGE MY MIND")
LISTS = {"REASONS": 5, "RISKS": 3, "DATA MISSING": None, "WHAT WOULD CHANGE MY MIND": None}
VERDICT = re.compile(r"^VERDICT:\s*(PASS WITH CONDITIONS|PASS|BLOCK)\b", re.M)


def system_prompt(role):
    """The body of agents/<role>.md, without its frontmatter and the generated-file note."""
    with open(os.path.join(PLUGIN, "agents", role + ".md"), encoding="utf-8") as fh:
        text = fh.read()
    if text.startswith("---\n"):
        text = text.split("\n---\n", 1)[1]
    return re.sub(r"<!--.*?-->\s*", "", text, count=1, flags=re.S).strip()


def parse_memo(text, role=None):
    """The memo's fields and the problems with them. The memo may sit in a code fence or after a short preamble.
    With `role`, the memo must be signed by that role."""
    body = text
    fence = re.search(r"```[a-z]*\n(.*?)```", text, re.S)
    if fence and "ROLE:" in fence.group(1):
        body = fence.group(1)
    start = body.find("ROLE:")
    body = body[start:] if start >= 0 else body
    fields, current, twice = {}, None, []
    for line in body.splitlines():
        head = re.match(r"^([A-Z][A-Z ]+):\s*(.*)$", line)
        if head and head.group(1) in FIELDS:
            current = head.group(1)
            if current in fields:
                twice.append(current)
            fields[current] = [] if current in LISTS else head.group(2).strip()
            if current in LISTS and head.group(2).strip():
                fields[current].append(head.group(2).strip())
        elif current in LISTS and line.strip().startswith("-"):
            fields[current].append(line.strip()[1:].strip())
    problems = ["%s is missing" % name for name in FIELDS if name not in fields]
    problems += ["%s appears twice" % name for name in dict.fromkeys(twice)]
    if role and "ROLE" in fields and fields["ROLE"].strip().upper() != role.upper():
        problems.append("ROLE must be %s, the role this memo was asked of, not %r" % (role.upper(), fields["ROLE"]))
    if "CONFIDENCE" in fields:
        try:
            if not 0.0 <= float(fields["CONFIDENCE"]) <= 1.0:
                problems.append("CONFIDENCE must be between 0.00 and 1.00")
        except ValueError:
            problems.append("CONFIDENCE must be a number between 0.00 and 1.00, not %r" % fields["CONFIDENCE"])
    if "REVERSIBLE" in fields and not re.match(r"(?i)(yes|no)\b", fields["REVERSIBLE"]):
        problems.append("REVERSIBLE must start with yes or no")
    for name, most in LISTS.items():
        if most is not None and len(fields.get(name, [])) > most:
            problems.append("%s has %d items; at most %d" % (name, len(fields[name]), most))
    if fields.get("POSITION", "").lower() == "none" and not fields.get("DATA MISSING"):
        problems.append("POSITION none needs DATA MISSING filled")
    elif fields.get("POSITION", "").lower() != "none" and "POSITION" in fields and not fields.get("REASONS"):
        problems.append("a position needs at least one reason")
    return fields, problems


class Memo:
    def __init__(self, role, text, fields, problems, runs):
        self.role, self.text, self.fields, self.problems, self.runs = role, text, fields, problems, runs

    @property
    def valid(self):
        return not self.problems

    @property
    def resent(self):
        return len(self.runs) > 1

    def summary(self):
        """Steps, tokens and cost of every run the memo took, the one sent back included."""
        usage = {}
        for run in self.runs:
            for key, value in run.usage.items():
                usage[key] = usage.get(key, 0) + value
        dollars = [r.dollars for r in self.runs]
        return {"stop": self.runs[-1].stop, "steps": sum(r.steps for r in self.runs), "usage": usage,
                "dollars": None if None in dollars else round(sum(dollars), 4), "detail": self.runs[-1].detail}


def labelled(events, role):
    """The events of one role's loop, each saying which role it came from, so parallel roles can be told apart."""
    events = events or (lambda kind, data: None)
    return lambda kind, data: events(kind, dict(data, role=role))


def consult(role, brief, model, project, limits=None, price=None, events=None, unattended=None, budget=None, session="deskloop"):
    """One role's memo on a framed question, in a context of its own. The role reads the project and runs the desk's
    scripts through the guard as exec-desk:<role>; it has no tool that writes a file, and its commands are the
    guard's to allow or hold. A role whose model fails is a memo marked invalid, not a lost review."""
    try:
        return _consult(role, brief, model, project, limits, price, labelled(events, role), unattended, budget, session)
    except Exception as error:   # one role's failure must not take the other memos and their cost with it
        failed = loops.Result("error", "", [], 0, {}, 0.0 if price else None, "%s: %s" % (type(error).__name__, error))
        return Memo(role, "", {}, ["the run failed: %s: %s" % (type(error).__name__, error)], [failed])


def _consult(role, brief, model, project, limits, price, events, unattended, budget, session):
    # A role's held calls are refused, attended or not: the roles run in parallel, and nobody can answer several
    # questions at once. A role says in its memo what it would have needed.
    gate = gates.Gate(project, agent="exec-desk:" + role, unattended=unattended, session=session)
    registry = toolbox.Registry(toolbox.project_tools(project, shell=True, writes=False), gate=gate, events=events)
    system = system_prompt(role)
    first = loops.run(brief, model, registry, system, limits, price, events, budget=budget)
    fields, problems = parse_memo(first.text, role)
    if not problems or first.stop != "done":
        return Memo(role, first.text, fields, problems if first.stop == "done" else problems + ["the run stopped: " + first.stop],
                    [first])
    again = ("Your memo does not follow the fixed format: %s. Send the whole memo again in the format from your "
             "instructions, and nothing else." % "; ".join(problems))
    second = loops.run(again, model, registry, system, limits, price, events, messages=first.messages, budget=budget)
    fields, problems = parse_memo(second.text, role)
    if second.stop != "done":
        problems = problems + ["the run stopped: " + second.stop]
    return Memo(role, second.text, fields, problems, [first, second])


def board_brief(question, memos):
    parts = ["The decision: " + question, ""]
    for memo in memos:
        if memo.valid:
            parts += ["Memo from the %s:" % memo.role.upper(), memo.text.strip(), ""]
        else:
            parts += ["The %s's memo did not follow the format and is left out: %s." % (memo.role.upper(), "; ".join(memo.problems)), ""]
    return "\n".join(parts)


class Review:
    def __init__(self, question, memos, board, verdict, budget=None):
        self.question, self.memos, self.board, self.verdict, self.budget = question, memos, board, verdict, budget

    def summary(self):
        # The shared budget counts every response, a role's that failed after spending included; the runs' own
        # sums are the fallback when no budget was kept.
        spent = [m.summary()["dollars"] for m in self.memos] + ([self.board.dollars] if self.board else [])
        dollars = None if None in spent else round(sum(spent), 4)
        if self.budget is not None and dollars is not None:
            dollars = round(max(dollars, self.budget.spent_dollars), 4)
        return {"question": self.question, "verdict": self.verdict, "dollars": dollars,
                "memos": [{"role": m.role, "valid": m.valid, "problems": m.problems, "resent": m.resent,
                           "position": m.fields.get("POSITION"), "confidence": m.fields.get("CONFIDENCE"),
                           **m.summary()} for m in self.memos],
                "board": self.board.summary() if self.board else None}


def review(question, models, project, roles=ROLES, limits=None, price=None, events=None, unattended=None, parallel=True,
           session="deskloop"):
    """The roles' memos in parallel, each from its own model client (`models` maps a role, and "board", to one), then
    the board's verdict on the memos that fit the contract. The token and dollar limits are for the whole review:
    every role, every memo sent back and the board spend from one budget."""
    limits = limits or loops.Limits()
    budget = loops.Budget(limits.tokens, limits.dollars)

    def one(role):
        return consult(role, question, models[role], project, limits, price, events, unattended, budget, session)

    if parallel:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(roles)) as pool:
            memos = list(pool.map(one, roles))
    else:
        memos = [one(role) for role in roles]
    if not any(m.valid for m in memos):
        return Review(question, memos, None, None, budget)
    gate = gates.Gate(project, agent="exec-desk:board", unattended=unattended, session=session)
    registry = toolbox.Registry(toolbox.project_tools(project, shell=False), gate=gate, events=labelled(events, "board"))
    if budget.over():
        return Review(question, memos, None, None, budget)
    board = loops.run(board_brief(question, memos), models["board"], registry, system_prompt("board"), limits, price,
                      labelled(events, "board"), budget=budget)
    found = VERDICT.search(board.text)
    return Review(question, memos, board, found.group(1) if found else None, budget)
