"""Estimate public GitHub callers exposed to paper1 findings via code search.
Run: python caller_exposure.py  (needs authenticated gh). Set CALLER_RAW=<path> to keep the raw hit list;
it names third-party repositories, so it is never written into the deposit. Repositories are printed as
anonymous ids (repo-NN, in sorted order), so the committed output names no one.
"""
import base64, datetime, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
LIBS = {"nixtla/statsforecast", "scikit-learn-contrib/mapie", "unit8co/darts",
        "sktime/sktime"}  # sktime wraps statsforecast: a library, not a caller
LIBNAMES = {"statsforecast", "mapie", "darts"}
OWN = "shivamlalakiya"
QUERIES = {
    "F1_statsforecast": ['"ConformalIntervals(" language:Python'],
    "F2_mapie": ['"allow_infinite_bounds=True" language:Python', '"allow_infinite_bounds = True" language:Python'],
    "F3_darts": ['"ConformalNaiveModel(" language:Python', '"ConformalQRModel(" language:Python'],
}

def gh(path, **params):
    cmd = ["gh", "api", "-X", "GET", path] + [a for k, v in params.items() for a in ("-f", f"{k}={v}")]
    for attempt in range(6):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            return json.loads(r.stdout)
        if "rate limit" in r.stderr.lower() or "403" in r.stderr or "secondary" in r.stderr.lower():
            time.sleep(30 * (attempt + 1)); continue
        return None
    return None

def search(q):
    hits = []
    for page in range(1, 11):
        time.sleep(7)
        d = gh("search/code", q=q, per_page=100, page=page)
        if not d or not d.get("items"):
            break
        hits += d["items"]
        if len(hits) >= d["total_count"]:
            break
    return hits

def content(repo, path):
    d = gh(f"repos/{repo}/contents/{path}")
    if not d or d.get("encoding") != "base64":
        return None
    return base64.b64decode(d["content"]).decode("utf-8", "replace")

def call_args(src, name):
    """Yield argument strings of each call `name(`, skipping class/def lines."""
    for m in re.finditer(r"(?<![\w.])(?:\w+\.)?" + re.escape(name) + r"\s*\(", src):
        line_start = src.rfind("\n", 0, m.start()) + 1
        if re.match(r"\s*(class|def)\s", src[line_start:m.start() + 1]) or src[line_start:m.start()].lstrip().startswith("#"):
            continue
        i, depth = m.end(), 1
        while i < len(src) and depth:
            depth += {"(": 1, ")": -1}.get(src[i], 0); i += 1
        yield src[m.end():i - 1]

def cls_sf(args):
    m = re.search(r"\bn_windows\s*=\s*([^,)\s]+)", args)
    if not m:
        first = args.split(",")[0].strip()
        if first and "=" not in first:  # positional: n_windows is the first parameter
            m = re.match(r"(.+)", first)
        else:
            return "absent"
    v = m.group(1)
    if re.fullmatch(r"\d+", v):
        return "present_lt9" if int(v) < 9 else "present_ge9"
    return "unparseable"

def main():
    who = subprocess.run(["gh", "api", "user", "--jq", ".login"], capture_output=True, text=True).stdout.strip()
    if who != OWN:
        sys.exit(f"gh logged in as {who!r}, expected {OWN}")
    date = datetime.date.today().isoformat()
    raw, summary = {}, {}
    cache = {}
    for finding, qs in QUERIES.items():
        per_repo, nhits = {}, 0
        raw[finding] = {"queries": qs, "hits": []}
        for q in qs:
            hits = search(q)
            nhits += len(hits)
            for h in hits:
                repo = h["repository"]["full_name"]
                low = repo.lower()
                excl = low in LIBS or low.split("/")[0] == OWN.lower() or (
                    h["repository"].get("fork") and low.split("/")[1] in LIBNAMES)
                rec = {"query": q, "repo": repo, "path": h["path"], "excluded": bool(excl)}
                if not excl:
                    key = (repo, h["path"])
                    if key not in cache:
                        cache[key] = content(repo, h["path"])
                    src = cache[key]
                    rec["fetched"] = src is not None
                    if src is not None:
                        if finding == "F1_statsforecast":
                            cs = [cls_sf(a) for a in call_args(src, "ConformalIntervals")] if "statsforecast" in src else []
                            rec["classes"] = cs
                        elif finding == "F2_mapie":
                            ok = "mapie" in src.lower() and re.search(r"allow_infinite_bounds\s*=\s*True", src)
                            rec["classes"] = ["allow_infinite_bounds_True"] if ok else []
                        else:
                            cs = []
                            for n in ("ConformalNaiveModel", "ConformalQRModel"):
                                for a in call_args(src, n):
                                    cs.append("cal_length_set" if re.search(r"\bcal_length\s*=\s*(?!None)", a) else "cal_length_unset")
                            rec["classes"] = cs
                raw[finding]["hits"].append(rec)
        # per-repo: worst class
        order = ["absent", "unparseable", "present_lt9", "present_ge9"] if finding == "F1_statsforecast" else None
        for rec in raw[finding]["hits"]:
            if rec["excluded"] or not rec.get("classes"):
                continue
            per_repo.setdefault(rec["repo"], set()).update(rec["classes"])
        summary[finding] = (nhits, per_repo, sum(r["excluded"] for r in raw[finding]["hits"]))
    if os.environ.get("CALLER_RAW"):
        json.dump({"date": date, "raw": raw}, open(os.environ["CALLER_RAW"], "w"), indent=1, sort_keys=True)

    p = print
    p("CALLER EXPOSURE PROBE (GitHub code search)")
    p(f"Query date: {date}")
    p("CAVEAT: GitHub code search is incomplete and capped at 1000 results per query, so every count below is a")
    p("lower bound on PUBLIC exposure and says nothing about private use. Hits are not de-duplicated against vendored copies.")
    for finding, qs in QUERIES.items():
        nhits, per_repo, nexcl = summary[finding]
        p(f"\n== {finding} ==")
        for q in qs:
            p(f"query: {q}")
        p(f"total hits: {nhits}; excluded (library repos incl. sktime, forks, author): {nexcl}")
        p(f"unique repos with a verified call: {len(per_repo)}")
        if finding == "F1_statsforecast":
            def worst(s):
                for c in ("absent", "present_lt9", "unparseable", "present_ge9"):
                    if c in s: return c
            cnt = {}
            for r, s in per_repo.items(): cnt[worst(s)] = cnt.get(worst(s), 0) + 1
            p("repos by worst call (absent=default n_windows=2): " + ", ".join(f"{k}={cnt[k]}" for k in sorted(cnt)))
            p(f"repos exposed (absent or n_windows<9): {cnt.get('absent',0)+cnt.get('present_lt9',0)}")
        elif finding == "F3_darts":
            cnt = {}
            for r, s in per_repo.items():
                k = "cal_length_set" if "cal_length_set" in s else "cal_length_unset"
                cnt[k] = cnt.get(k, 0) + 1
            p("repos by class: " + ", ".join(f"{k}={cnt[k]}" for k in sorted(cnt)))
        for i, r in enumerate(sorted(per_repo), 1):
            p(f"  repo-{i:02d}: {','.join(sorted(per_repo[r]))}")

if __name__ == "__main__":
    main()
