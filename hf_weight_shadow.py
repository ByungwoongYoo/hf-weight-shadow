"""Compare Hub LFS hashes before choosing checkpoints for an evaluation."""

import argparse
import json
import re
import sys
from http.client import HTTPException
from itertools import combinations
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

LIMIT = 8 * 1024 * 1024
SINGLE = "model.safetensors"
INDEX = SINGLE + ".index.json"
SHARD = re.compile(r"model-([0-9]{5})-of-([0-9]{5})\.safetensors")
NAME = r"[A-Za-z0-9_][A-Za-z0-9._-]*"
WARNINGS = {"SHADOW_RISK", "REPEATED_SINGLE", "REPEATED_SHARDS", "REPEATED_BOTH"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch(repo, ref):
    url = ("https://huggingface.co/api/models/" + repo
           + "/revision/" + quote(ref, safe="") + "?blobs=true")
    req = Request(url, headers={"Accept": "application/json",
                                 "User-Agent": "hf-weight-shadow/0.1.0"})
    try:
        with build_opener(NoRedirect).open(req, timeout=20) as response:
            data = response.read(LIMIT + 1)
    except HTTPError as exc:
        raise ValueError(f"{ref}: Hub HTTP {exc.code}. Check the public repo and ref.") from exc
    except (OSError, HTTPException) as exc:
        raise ValueError(f"{ref}: could not read Hub metadata") from exc
    if len(data) > LIMIT:
        raise ValueError(f"{ref}: metadata exceeds 8 MiB")
    try:
        return json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{ref}: invalid Hub JSON") from exc


def digest(file, label):
    lfs = file.get("lfs")
    value = lfs.get("sha256") if isinstance(lfs, dict) else None
    if not isinstance(value, str) or not re.fullmatch("[a-fA-F0-9]{64}", value):
        raise ValueError(f"{label}: missing or invalid LFS SHA-256")
    return value.lower()


def inspect_revision(ref, data):
    if not isinstance(data, dict) or not isinstance(data.get("siblings"), list):
        raise ValueError(f"{ref}: expected a Hub file listing")
    sha = data.get("sha")
    if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{40}", sha):
        raise ValueError(f"{ref}: missing or invalid commit ID")
    if re.fullmatch("[a-fA-F0-9]{40}", ref) and sha != ref.lower():
        raise ValueError(f"{ref}: returned commit does not match requested ID")

    single = None
    indexed = False
    total = None
    shards = {}
    seen = set()
    for item in data["siblings"]:
        if not isinstance(item, dict) or not isinstance(item.get("rfilename"), str):
            raise ValueError(f"{ref}: invalid file listing entry")
        name = item["rfilename"]
        if name in seen:
            raise ValueError(f"{ref}: duplicate file listing entry")
        seen.add(name)
        if name == SINGLE:
            single = digest(item, f"{ref}/{SINGLE}")
        elif name == INDEX:
            indexed = True
        elif match := SHARD.fullmatch(name):
            number, count = map(int, match.groups())
            if not 1 <= number <= count or total not in (None, count):
                raise ValueError(f"{ref}: inconsistent shard numbering")
            total = count
            shards[name] = digest(item, f"{ref}/{name}")

    if indexed or shards:
        if not indexed or len(shards) != total:
            raise ValueError(f"{ref}: expected an index and all numbered shards")
    elif single is None:
        raise ValueError(f"{ref}: no supported root Safetensors layout")
    return {"ref": ref, "commit": sha, "single": single, "shards": dict(sorted(shards.items()))}


def compare(a, b):
    single = shards = None
    if a["single"] and b["single"]:
        single = a["single"] == b["single"]
    if a["shards"] and b["shards"]:
        # A rename or permutation alone does not change the multiset.
        shards = sorted(a["shards"].values()) == sorted(b["shards"].values())
    if single is None and shards is None:
        raise ValueError(f"{a['ref']} and {b['ref']}: no shared layout")
    if a["commit"] == b["commit"]:
        if (a["single"], a["shards"]) != (b["single"], b["shards"]):
            raise ValueError("inconsistent metadata for one commit")
        kind = "ALIAS"
    elif single and shards is False:
        kind = "SHADOW_RISK"
    elif single and shards:
        kind = "REPEATED_BOTH"
    elif single:
        kind = "REPEATED_SINGLE"
    elif shards:
        kind = "REPEATED_SHARDS"
    else:
        kind = "DISTINCT"
    return {"left": a["ref"], "right": b["ref"], "kind": kind,
            "same_single": single, "same_shards": shards}


def demo():
    revisions = []
    for step, digit in [("step1", "1"), ("step2", "2")]:
        files = [{"rfilename": SINGLE, "lfs": {"sha256": "a" * 64}},
                 {"rfilename": INDEX}]
        for n in (1, 2):
            files.append({"rfilename": f"model-{n:05}-of-00002.safetensors",
                          "lfs": {"sha256": (digit + str(n)) * 32}})
        revisions.append(inspect_revision(step, {"sha": digit * 40, "siblings": files}))
    return revisions


def check(repo, refs):
    if len(repo) > 192 or not re.fullmatch(f"{NAME}/{NAME}", repo):
        raise ValueError("use a public model ID in owner/name form")
    if not 2 <= len(refs) <= 12 or len(set(refs)) != len(refs):
        raise ValueError("provide 2 to 12 unique refs")
    for ref in refs:
        if len(ref) > 256 or not all(re.fullmatch(NAME, part) for part in ref.split("/")):
            raise ValueError("use branch names, tags or commit IDs with simple ASCII names")
    return [inspect_revision(ref, fetch(repo, ref)) for ref in refs]


def show(report):
    print(report["repo"] or "Offline demo (synthetic metadata)")
    for item in report["revisions"]:
        short = item["single"][:12] if item["single"] else "-"
        print(f"{item['ref']} @ {item['commit'][:12]}  single={short}  shards={len(item['shards'])}")
    status = {True: "same", False: "different", None: "n/a"}
    for pair in report["comparisons"]:
        print(f"{pair['kind']}  {pair['left']} vs {pair['right']}  "
              f"single={status[pair['same_single']]}  shards={status[pair['same_shards']]}")
    if any(p["kind"] in WARNINGS for p in report["comparisons"]):
        print("Check which files your loader selects before comparing these revisions.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    offline = modes.add_parser("demo", help="show a warning with synthetic metadata")
    online = modes.add_parser("check", help="compare 2 to 12 refs on the public Hub")
    online.add_argument("repo", metavar="OWNER/MODEL")
    online.add_argument("refs", metavar="REF", nargs="+")
    for mode in (offline, online):
        mode.add_argument("--json", action="store_true", help="print full hashes as JSON")
    args = parser.parse_args(argv)
    try:
        revisions = demo() if args.mode == "demo" else check(args.repo, args.refs)
        pairs = [compare(a, b) for a, b in combinations(revisions, 2)]
    except ValueError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"Cannot compare: {exc}", file=sys.stderr)
        return 2
    report = {"repo": getattr(args, "repo", None), "revisions": revisions, "comparisons": pairs}
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        show(report)
    return int(any(p["kind"] in WARNINGS for p in pairs))


if __name__ == "__main__":
    sys.exit(main())
