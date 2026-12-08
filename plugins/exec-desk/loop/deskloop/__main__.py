"""Command line for the own loop.

  python3 loop/deskloop ask "How long is our runway?" --project .
  python3 loop/deskloop ask "..." --role cfo --dollars 1.50
  python3 loop/deskloop review "Should we raise the price to 29 USD?" --roles ceo,cfo,coo --record runs/pricing
  python3 loop/deskloop review "..." --replay runs/pricing

`ask` runs the desk (or one role with --role) on a question. `review` runs the board loop: role memos in
parallel, each in its own context, then the board. --record writes what the model said to a cassette (a file for
`ask`, a folder with one file per role for `review`); --replay answers from one without a network or a key.
Events go to .exec/trace.jsonl when the project has a desk. Exit status: 0 when the run ended with an answer,
1 when it stopped for any other reason, 2 for bad arguments.
"""
import argparse, datetime, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deskloop import loop as loops, model as models, gate as gates, tools as toolbox, roles as rolesmod  # noqa: E402


def _desk_trace():
    """The desk's trace.py, loaded by path: the standard library has a module called trace too."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("exec_desk_trace", os.path.join(toolbox.SCRIPTS, "trace.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


desk_trace = _desk_trace()


def new_session():
    """One id per run, for the trace and for the guard, so a marker one run leaves never covers the next."""
    return "deskloop-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")


def events_for(project, quiet, session):
    path = os.path.join(project, ".exec", "trace.jsonl")

    def events(kind, data):
        if os.path.isdir(os.path.join(project, ".exec")):
            try:
                desk_trace.append(path, "loop_" + kind, agent="deskloop", session=session, data=data)
            except OSError:
                pass   # the trace is a diagnostic: a linked or unwritable trace.jsonl does not stop the run
        if not quiet and kind in ("tool_refused", "tool_failed", "run_end"):
            sys.stderr.write("[%s] %s\n" % (kind, json.dumps(data, ensure_ascii=False)[:300]))
    return events


def client(args, name, project):
    places = {"{PROJECT}": project, "{SCRIPTS}": toolbox.SCRIPTS}
    if args.replay:
        path = args.replay if args.cmd == "ask" else os.path.join(args.replay, name + ".jsonl")
        return models.Replay(path, places)
    real = models.Messages(model=args.model, max_tokens=args.max_tokens)
    if args.record:
        path = args.record if args.cmd == "ask" else os.path.join(args.record, name + ".jsonl")
        if os.path.exists(path):
            sys.exit("%s exists; record into a new file so a cassette holds one run" % path)
        return models.Recorder(real, path, places)
    return real


def main(argv=None):
    ap = argparse.ArgumentParser(prog="deskloop", description=__doc__.splitlines()[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ask", "review"):
        p = sub.add_parser(name, allow_abbrev=False)
        p.add_argument("question")
        p.add_argument("--project", default=".")
        p.add_argument("--model", default=models.DEFAULT_MODEL)
        p.add_argument("--max-tokens", type=int, default=8000, help="output tokens per response")
        p.add_argument("--steps", type=int, default=30, help="requests to the model per loop")
        p.add_argument("--tokens", type=int, default=None, help="input and output tokens in all (for review: every role and the board)")
        p.add_argument("--dollars", type=float, default=None, help="USD in all (for review: every role and the board); needs a known price")
        p.add_argument("--seconds", type=int, default=None)
        p.add_argument("--price-in", type=float, default=None, help="USD per million input tokens")
        p.add_argument("--price-out", type=float, default=None, help="USD per million output tokens")
        p.add_argument("--unattended", default=None, help="a routine name: the guard applies its unattended rules, and held calls are refused")
        p.add_argument("--record", default=None)
        p.add_argument("--replay", default=None)
        p.add_argument("--json", action="store_true")
        p.add_argument("--quiet", action="store_true")
        if name == "ask":
            p.add_argument("--role", choices=("desk",) + rolesmod.ROLES, default="desk")
        else:
            p.add_argument("--roles", default=",".join(rolesmod.ROLES))
    args = ap.parse_args(argv)
    if args.record and args.replay:
        ap.error("--record and --replay exclude each other")
    project = os.path.realpath(args.project)
    if not os.path.isdir(os.path.join(project, ".exec")):
        sys.stderr.write("%s has no .exec/ folder: run /exec-desk:init there first, so the guard has rules to apply\n" % project)
        return 2
    price = models.PRICES.get(args.model)
    if args.price_in is not None or args.price_out is not None:
        if args.price_in is None or args.price_out is None:
            ap.error("give both --price-in and --price-out")
        price = {"input": args.price_in, "output": args.price_out}
    if args.dollars is not None and not price:
        ap.error("--dollars needs a price: %s is not in the table, so give --price-in and --price-out" % args.model)
    limits = loops.Limits(args.steps, args.tokens, args.dollars, args.seconds)
    session = new_session()
    events = events_for(project, args.quiet, session)

    if args.cmd == "ask":
        agent = None if args.role == "desk" else "exec-desk:" + args.role
        ask = gates.refuse if args.unattended is not None or not sys.stdin.isatty() else gates.terminal
        gate = gates.Gate(project, agent=agent, unattended=args.unattended, ask=ask, session=session)
        registry = toolbox.Registry(toolbox.project_tools(project, shell=True, writes=args.role == "desk")
                                    + toolbox.desk_tools(project), gate=gate, events=events)
        result = loops.run(args.question, client(args, args.role, project), registry, rolesmod.system_prompt(args.role),
                           limits, price, events)
        print(json.dumps(result.summary(), indent=1) if args.json else result.text)
        if result.stop != "done":
            sys.stderr.write("stopped: %s %s\n" % (result.stop, result.detail))
        return 0 if result.stop == "done" else 1

    roles = tuple(r.strip() for r in args.roles.split(",") if r.strip())
    unknown = [r for r in roles if r not in rolesmod.ROLES]
    if unknown or not roles:
        ap.error("roles are %s" % ", ".join(rolesmod.ROLES))
    clients = {name: client(args, name, project) for name in roles + ("board",)}
    outcome = rolesmod.review(args.question, clients, project, roles, limits, price, events, args.unattended, session=session)
    if args.json:
        print(json.dumps(outcome.summary(), indent=1, ensure_ascii=False))
    else:
        for memo in outcome.memos:
            print(memo.text.strip() if memo.valid else "%s: no valid memo (%s)" % (memo.role.upper(), "; ".join(memo.problems)))
            print()
        print(outcome.board.text if outcome.board else "No role produced a valid memo, so the board did not sit.")
    return 0 if outcome.verdict else 1


if __name__ == "__main__":
    sys.exit(main())
