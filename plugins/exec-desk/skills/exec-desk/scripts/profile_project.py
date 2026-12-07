#!/usr/bin/env python3
"""Build .exec/profile.json: what kind of project this is and where its data lives.

Reads file names and dependency manifests only. Never opens .env files, keys or
source bodies. Everything inferred is marked as inferred; a person confirms it.
"""
import argparse, datetime, json, os, re, subprocess, sys

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "dist", "build", "__pycache__",
             ".next", "target", ".exec", "vendor", ".mypy_cache", ".pytest_cache"}
LANG = {".py": "python", ".ts": "typescript", ".tsx": "typescript", ".js": "javascript",
        ".jsx": "javascript", ".go": "go", ".rs": "rust", ".java": "java", ".rb": "ruby",
        ".sql": "sql", ".ipynb": "notebook", ".tex": "latex", ".md": "markdown",
        ".swift": "swift", ".kt": "kotlin", ".cs": "csharp", ".php": "php"}
SERVICES = {  # dependency substring -> (service, role that reads it)
    "stripe": ("stripe", "cfo"), "sentry": ("sentry", "cto"), "supabase": ("supabase", "cto"),
    "posthog": ("posthog", "ceo"), "openai": ("openai", "cto"), "anthropic": ("anthropic", "cto"),
    "prisma": ("database", "cto"), "sqlalchemy": ("database", "cto"), "resend": ("email", "coo"),
    "sendgrid": ("email", "coo"), "twilio": ("messaging", "coo")}
FRAMEWORKS = ["next", "react", "vue", "svelte", "django", "fastapi", "flask", "express",
              "torch", "tensorflow", "scikit-learn", "numpyro", "pymc", "pandas"]
TRADING = ["vectorbt", "backtrader", "zipline", "ccxt", "ib_async", "ib_insync", "nautilus",
           "cvxpy", "quantstats"]
INFRA_FILES = {"vercel.json": "vercel", "railway.json": "railway", "railway.toml": "railway",
               "fly.toml": "fly", "wrangler.toml": "cloudflare", "Dockerfile": "docker",
               "docker-compose.yml": "docker", "netlify.toml": "netlify", "render.yaml": "render"}
FOCUS = {  # project type -> what each role concentrates on
    "saas-product": {"ceo": "customer, positioning, the one metric that matters",
                     "coo": "delivery cadence, support load, onboarding", "cfo": "runway, unit economics, pricing",
                     "cto": "reliability, security, build versus buy", "board": "moat, market size, burn versus learning"},
    "research": {"ceo": "thesis, contribution, who changes a decision", "coo": "phases, gates, deadlines",
                 "cfo": "hours, compute and token budget", "cto": "reproducibility, data provenance, tooling",
                 "board": "novelty, falsifiability, collision with prior work"},
    "trading-research": {"ceo": "which edge and why it should exist", "coo": "research pipeline and review cadence",
                         "cfo": "capital at risk, costs, capacity", "cto": "data integrity, backtest correctness, execution",
                         "board": "overfitting, look-ahead, sample size"},
    "library": {"ceo": "who the user is and what job the library does", "coo": "release process, issue triage",
                "cfo": "maintenance cost in hours", "cto": "API stability, tests, compatibility",
                "board": "adoption evidence, alternative libraries"},
    "internal-tool": {"ceo": "which process it replaces and for whom", "coo": "rollout, training, ownership",
                      "cfo": "hours saved versus hours spent", "cto": "integration, access control, upkeep",
                      "board": "is the process worth keeping at all"},
    "content-site": {"ceo": "audience and promise", "coo": "publishing cadence", "cfo": "cost per piece, revenue per visitor",
                     "cto": "performance, SEO, hosting cost", "board": "distribution and differentiation"},
    "unknown": {"ceo": "what the project is for", "coo": "who does what by when", "cfo": "what it costs",
                "cto": "what it is built on", "board": "why this and why now"}}


def walk(root, limit=20000):
    files, truncated = [], False
    for base, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for n in names:
            files.append(os.path.relpath(os.path.join(base, n), root))
            if len(files) >= limit:
                return files, True
    return files, truncated


def read_small(path, cap=400_000):
    try:
        if os.path.getsize(path) > cap:
            return ""
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def dependencies(root, files):
    deps = set()
    for rel in files:
        name = os.path.basename(rel)
        if rel.count(os.sep) > 2:
            continue
        text = ""
        if name == "package.json":
            try:
                data = json.loads(read_small(os.path.join(root, rel)) or "{}")
                for key in ("dependencies", "devDependencies"):
                    deps.update(k.lower() for k in (data.get(key) or {}))
            except json.JSONDecodeError:
                pass
        elif name in ("requirements.txt", "pyproject.toml", "Pipfile", "go.mod", "Cargo.toml", "Gemfile"):
            text = read_small(os.path.join(root, rel)).lower()
            deps.update(re.findall(r"[a-z0-9][a-z0-9_.\-]{1,40}", text))
    return deps


def git(root, *args):
    try:
        out = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=20)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def git_stats(root):
    if not git(root, "rev-parse", "--is-inside-work-tree"):
        return {"is_git": False}
    count = lambda since: len([l for l in git(root, "log", "--since=" + since, "--pretty=%h").splitlines() if l])
    authors = {l for l in git(root, "log", "--since=180 days ago", "--pretty=%ae").splitlines() if l}
    first = git(root, "log", "--reverse", "--pretty=%ad", "--date=short").splitlines()
    return {"is_git": True, "commits_30d": count("30 days ago"), "commits_90d": count("90 days ago"),
            "contributors_180d": len(authors), "first_commit": first[0] if first else None}


def classify(files, deps, langs):
    names = {os.path.basename(f) for f in files}
    tops = {f.split(os.sep)[0] for f in files}
    score, why = {k: 0 for k in FOCUS if k != "unknown"}, {k: [] for k in FOCUS}

    def add(kind, points, reason):
        score[kind] += points
        why[kind].append(reason)

    if any(d.startswith("stripe") or "stripe" in d for d in deps):
        add("saas-product", 3, "payments dependency")
    if {"next", "react", "vue", "svelte"} & deps and ({"supabase", "prisma"} & {d.split("/")[-1] for d in deps} or any("supabase" in d for d in deps)):
        add("saas-product", 2, "web framework with a database client")
    if any(n in INFRA_FILES for n in names):
        add("saas-product", 1, "deployment configuration")
    if {"prereg", "paper", "manuscript"} & tops or langs.get("latex", 0) > 0:
        add("research", 3, "preregistration, paper or LaTeX sources")
    if langs.get("notebook", 0) >= 3:
        add("research", 1, "several notebooks")
    if any(t in d for d in deps for t in TRADING) or {"strategies", "backtests", "backtest"} & tops:
        add("trading-research", 3, "trading or backtesting dependencies or folders")
    if ({"pyproject.toml", "setup.py", "Cargo.toml"} & names or "package.json" in names) and not any(n in INFRA_FILES for n in names) \
            and not score["saas-product"]:
        add("library", 2, "package manifest without deployment or payments")
    if {"skills", ".claude-plugin"} & tops:
        add("library", 2, "plugin or skills layout")
    if {"scripts", "ops", "automation"} & tops and not score["saas-product"]:
        add("internal-tool", 1, "scripts or automation folders")
    if {"content", "posts", "blog"} & tops or {"astro", "gatsby", "hugo"} & deps:
        add("content-site", 2, "content folders or a static site generator")
    best = max(score, key=score.get)
    if score[best] == 0:
        return "unknown", 0.0, ["no decisive signal"]
    total = sum(score.values())
    return best, round(score[best] / total, 2), why[best]


def stage(files, deps, names, gitinfo):
    has_tests = any(re.search(r"(^|/)(tests?|__tests__)/|(_test|\.test|\.spec)\.", f.replace(os.sep, "/")) for f in files)
    has_ci = any(f.replace(os.sep, "/").startswith(".github/workflows/") for f in files)
    monitoring = any("sentry" in d or "posthog" in d for d in deps)
    payments = any("stripe" in d for d in deps)
    deploy = any(n in INFRA_FILES for n in names)
    if payments and monitoring and deploy:
        return "live", ["payments, monitoring and deployment configuration present"]
    if deploy or (has_tests and has_ci):
        return "build", ["deployment configuration or tests with CI present"]
    if len(files) < 25 and not has_tests:
        return "idea", ["few files and no tests"]
    return "build", ["working code without production signals"]


def build(root, today):
    files, truncated = walk(root)
    langs = {}
    for f in files:
        lang = LANG.get(os.path.splitext(f)[1].lower())
        if lang:
            langs[lang] = langs.get(lang, 0) + 1
    names = {os.path.basename(f) for f in files}
    deps = dependencies(root, files)
    ptype, confidence, reasons = classify(files, deps, langs)
    stg, stage_reasons = stage(files, deps, names, None)
    services, sources = sorted({SERVICES[k][0] for k in SERVICES if any(k in d for d in deps)}), {}
    for key, (service, role) in SERVICES.items():
        if any(key in d for d in deps):
            sources.setdefault(role, [])
            if service not in sources[role]:
                sources[role].append(service)
    infra = sorted({INFRA_FILES[n] for n in names if n in INFRA_FILES})
    if infra:
        sources.setdefault("cto", [])
        sources["cto"] += [i for i in infra if i not in sources["cto"]]
    return {
        "schema_version": 1, "generated": today, "root": os.path.basename(os.path.abspath(root)),
        "inferred": {"project_type": ptype, "type_confidence": confidence, "type_evidence": reasons,
                     "stage": stg, "stage_evidence": stage_reasons},
        "human": {"confirmed": False, "project_type": None, "stage": None, "one_line": None,
                  "customer": None, "north_star_metric": None, "constraints": []},
        "stack": {"languages": dict(sorted(langs.items(), key=lambda kv: -kv[1])),
                  "frameworks": sorted(f for f in FRAMEWORKS if f in deps), "infrastructure": infra,
                  "services": services, "has_ci": any(f.replace(os.sep, "/").startswith(".github/workflows/") for f in files),
                  "has_license": any(n.upper().startswith("LICENSE") for n in names),
                  "file_count": len(files), "scan_truncated": truncated},
        "activity": git_stats(root),
        "data_sources": {role: sorted(v) for role, v in sorted(sources.items())},
        "role_focus": FOCUS[ptype]}


def merge_human(new, old):
    """Keep everything a person confirmed; refresh everything inferred."""
    if isinstance(old, dict) and isinstance(old.get("human"), dict):
        new["human"] = {**new["human"], **old["human"]}
        chosen = new["human"].get("project_type")
        if new["human"].get("confirmed") and chosen in FOCUS:
            new["role_focus"] = FOCUS[chosen]
    return new


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default=None, help="default: <root>/.exec/profile.json")
    ap.add_argument("--today", default=datetime.date.today().isoformat())
    ap.add_argument("--print", action="store_true", help="print the profile instead of writing it")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.root):
        sys.exit("not a directory: " + a.root)
    profile = build(a.root, a.today)
    out = a.out or os.path.join(a.root, ".exec", "profile.json")
    if os.path.exists(out):
        try:
            with open(out, encoding="utf-8") as fh:
                profile = merge_human(profile, json.load(fh))
        except (OSError, ValueError) as err:
            sys.exit("%s exists but cannot be read (%s). It may hold confirmed answers, so it was left untouched: "
                     "repair it or move it away, then run this again." % (out, err))
    text = json.dumps(profile, indent=2, ensure_ascii=False) + "\n"
    if a.print:
        sys.stdout.write(text)
        return 0
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
