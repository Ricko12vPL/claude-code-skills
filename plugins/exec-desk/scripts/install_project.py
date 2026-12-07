#!/usr/bin/env python3
"""Put the whole desk inside a repository, so the team travels with the code.

  python3 install_project.py --project .            copy or update the desk in .claude/skills/exec-desk/
  python3 install_project.py --project . --check    exit 1 if the copy differs from what was installed
  python3 install_project.py --project . --uninstall

Claude Code loads a plugin folder kept under a project's .claude/skills/ as a plugin of that project, so
everyone who clones the repository and trusts it gets the same agents, commands, hooks and scripts at the
same version, and a scheduled task that runs on a fresh clone finds the desk's files at a fixed path.
Commit the folder. This script never replaces or removes a file it did not write.
"""
import argparse, datetime, hashlib, json, os, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(".claude", "skills", "exec-desk")
PARTS = (".claude-plugin", "agents", "commands", "hooks", "skills", "scripts", "LICENSE", "README.md", "SECURITY.md", "CHANGELOG.md")
MANIFEST = "EMBEDDED.json"


def digest(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def source_files():
    """Relative paths of everything a running desk needs. Tests, evals, build tools and caches stay behind."""
    files = []
    for part in PARTS:
        path = os.path.join(ROOT, part)
        if os.path.isfile(path):
            files.append(part)
        for base, dirs, names in os.walk(path):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            files += [os.path.relpath(os.path.join(base, n), ROOT) for n in sorted(names) if not n.endswith((".pyc", ".lock"))]
    return [f.replace(os.sep, "/") for f in files]


def plugin_version():
    """The version in this copy's plugin.json, or None when that file is missing or damaged."""
    try:
        with open(os.path.join(ROOT, ".claude-plugin", "plugin.json"), encoding="utf-8") as fh:
            return json.load(fh).get("version")
    except (OSError, ValueError, AttributeError):
        return None


def read_manifest(target):
    try:
        with open(os.path.join(target, MANIFEST), encoding="utf-8") as fh:
            data = json.load(fh)
        ours = isinstance(data, dict) and data.get("plugin") == "exec-desk" and isinstance(data.get("files"), dict)
        return data if ours else None   # a manifest some other tool wrote gives this script no claim on the directory
    except (OSError, ValueError):
        return None


def outside(rel):
    """Is this manifest entry anything but a plain path inside the copy?"""
    return not isinstance(rel, str) or not rel or os.path.isabs(rel) or "\\" in rel or rel != os.path.normpath(rel) \
        or ".." in rel.split("/")


def first_link(target):
    """A symbolic link anywhere inside the copy, or None. The copy is written and removed only through real directories."""
    for base, dirs, names in os.walk(target):
        for name in dirs + names:
            if os.path.islink(os.path.join(base, name)):
                return os.path.relpath(os.path.join(base, name), target)
    return None


def compare(target, manifest):
    changed, missing = [], []
    for rel, want in sorted(manifest["files"].items()):
        path = os.path.join(target, rel)
        if not os.path.isfile(path):
            missing.append(rel)
        elif digest(path) != want:
            changed.append(rel)
    return changed, missing


def remove_ours(target, manifest):
    for rel in list(manifest["files"]) + [MANIFEST]:
        path = os.path.join(target, rel)
        if os.path.isfile(path) and not os.path.islink(path):
            os.remove(path)
    for base, dirs, names in os.walk(target, topdown=False):
        if base != target and not os.listdir(base):
            os.rmdir(base)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--project", default=".")
    one = ap.add_mutually_exclusive_group()
    one.add_argument("--check", action="store_true")
    one.add_argument("--uninstall", action="store_true")
    args = ap.parse_args(argv)
    project = os.path.realpath(args.project)
    target = os.path.join(project, TARGET)
    fail = lambda text: (print("install_project: " + text, file=sys.stderr), 2)[1]
    if not os.path.isdir(project):
        return fail("%s is not a directory" % args.project)
    for path in (os.path.join(project, ".claude"), os.path.join(project, ".claude", "skills"), target):
        if os.path.islink(path):
            return fail("%s is a symbolic link; the desk is only written into real directories" % path)
    if os.path.realpath(ROOT) == os.path.realpath(target) and not args.check:
        return fail("this is the embedded copy itself; it can --check itself, but run the script from the installed plugin to update or remove it")
    link = first_link(target) if os.path.isdir(target) else None
    if link:
        return fail("%s holds a symbolic link (%s); remove it yourself, the desk is only written through real directories" % (target, link))
    manifest = read_manifest(target)
    if manifest and any(outside(rel) for rel in manifest["files"]):
        return fail("the manifest in %s names paths outside the copy, so it was not written by this script; "
                    "nothing was changed. Remove the directory yourself." % target)
    if args.uninstall:   # only ever removes the files the manifest lists, so a foreign directory is simply left alone
        if manifest:
            remove_ours(target, manifest)
        left = os.listdir(target) if os.path.isdir(target) else []
        if os.path.isdir(target) and not left:
            os.rmdir(target)
        print(json.dumps({"path": target, "removed": bool(manifest), "left_in_place": sorted(left)}))
        return 0
    if os.path.lexists(target) and os.listdir(target) and manifest is None:
        return fail("%s exists and was not written by exec-desk; move it away or remove it yourself" % target)
    if args.check:
        if manifest is None:
            print(json.dumps({"path": target, "embedded": False}))
            return 1
        changed, missing = compare(target, manifest)
        print(json.dumps({"path": target, "embedded": True, "version": manifest.get("version"), "plugin_version": plugin_version(),
                          "changed": changed, "missing": missing}))
        return 1 if changed or missing else 0
    version = plugin_version()
    if not version:
        return fail("this plugin's own .claude-plugin/plugin.json cannot be read; nothing was changed")
    wanted = source_files()
    unowned = [rel for rel in wanted if os.path.lexists(os.path.join(target, rel)) and rel not in (manifest or {"files": {}})["files"]]
    if unowned:
        return fail("%s holds files this script did not write (%s); move them away first, nothing was changed"
                    % (target, ", ".join(unowned[:5])))
    if manifest:
        remove_ours(target, manifest)   # an update drops files the new version no longer has
    files = {}
    for rel in wanted:
        destination = os.path.join(target, rel)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, rel), destination)
        files[rel] = digest(destination)
    with open(os.path.join(target, MANIFEST), "w", encoding="utf-8") as fh:
        json.dump({"plugin": "exec-desk", "version": version, "installed": datetime.date.today().isoformat(),
                   "note": "Written by exec-desk scripts/install_project.py. Update or remove it with that script.",
                   "files": files}, fh, indent=2)
        fh.write("\n")
    print(json.dumps({"path": target, "version": version, "files": len(files),
                      "next": "commit %s; in an open session run /reload-plugins" % TARGET.replace(os.sep, "/")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
