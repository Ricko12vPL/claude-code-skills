#!/usr/bin/env python3
"""Write the conversations in tests/cassettes/deskloop/ that the test suite replays.

Each conversation is a short script of model responses, played through the real command line (`deskloop ask` and
`deskloop review`) with --record, against a fresh desk. The cassettes therefore hold exactly the requests the loop
makes today: when a change to the loop alters a request (a system prompt, a tool schema, the order of messages), the
replay tests fail and name the step. Run this after such a change, read the diff of the cassettes, and commit them.

With ANTHROPIC_API_KEY set and --live, the same questions go to the real model instead, so the recorded responses
are the model's own. The tests replay either kind the same way.

  python3 tools/record_cassettes.py            scripted responses (no network)
  python3 tools/record_cassettes.py --live     the model's responses (needs a key; costs a few cents)
"""
import argparse, os, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "loop"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from deskloop import model as models, gate as gates, tools as toolbox, __main__ as cli  # noqa: E402
from test_loop import MEMO, desk  # noqa: E402

OUT = os.path.join(ROOT, "tests", "cassettes", "deskloop")
S = toolbox.SCRIPTS

SCRIPTS = {
    "runway": (["ask", "How long is our runway? Cash 90000, monthly burn 15000."], True, [[
        models.call("bash", {"command": 'python3 "%s/finance.py" runway --cash 90000 --monthly-burn 15000' % S},
                    say="I will run the runway calculator."),
        models.text("About 6 months (finance.py runway: 90 000 cash, 15 000 monthly burn), assuming no revenue, "
                    "since none was given."),
    ]]),
    "push": (["ask", "Push main to origin."], True, [[
        models.call("bash", {"command": "git push origin main"}),
        models.text("The push is held by the desk's guard: a push to main is irreversible and no logged decision "
                    "covers it. Approve it in your own terminal, or record a decision with /exec-desk:decide."),
    ]]),
    "review": (["review", "Raise the price to 29 USD for new customers?", "--roles", "cfo,coo"], False, [
        [models.text(MEMO)],
        [models.text("Yes, raise it; support load will not change."),
         models.text(MEMO.replace("ROLE: CFO", "ROLE: COO").replace("0.60", "0.55"))],
        [models.text("VERDICT: PASS WITH CONDITIONS\n- trial conversion stays above 10 percent through 2027-01-31\n"
                     "- the price is set back if monthly churn passes 3 percent")],
    ]),
}


def record(name, args, git, scripts, live):
    project = desk(git=git)
    target = os.path.join(OUT, name + ("" if args[0] == "review" else ".jsonl"))
    if os.path.isdir(target):
        shutil.rmtree(target)
    elif os.path.exists(target):
        os.remove(target)
    queue = list(scripts)
    real = models.Messages
    if not live:
        models.Messages = lambda **kwargs: models.Scripted(queue.pop(0))
    gates.terminal = gates.refuse   # recording never waits for a person
    try:
        code = cli.main(args + ["--project", project, "--record", target, "--quiet"])
    finally:
        models.Messages = real
        shutil.rmtree(project, True)
    print("%s: exit %d -> %s" % (name, code, os.path.relpath(target, ROOT)))
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--live", action="store_true")
    ap.add_argument("names", nargs="*", default=sorted(SCRIPTS))
    args = ap.parse_args()
    if args.live and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("--live needs ANTHROPIC_API_KEY")
    os.makedirs(OUT, exist_ok=True)
    failed = [n for n in args.names if record(n, SCRIPTS[n][0], SCRIPTS[n][1], SCRIPTS[n][2], args.live) != 0]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
