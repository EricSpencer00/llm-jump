"""The ledger: every result a model reached past its own stated limit, re-verified and dated.

One line per (model, problem, set). A model is scored on lines dated after its training cutoff:
the ledger is the hindsight that history gave GPT-1900, made on purpose.
"""
import glob, json, os, subprocess, sys
from check import check

rows, seen = [], set()
for path in sorted(glob.glob("results/gap*.json")):
    d = json.load(open(path))
    if not isinstance(d, dict) or "arms" not in d:
        continue
    date = subprocess.run(["git", "log", "-1", "--format=%as", "--", path], capture_output=True, text=True).stdout.strip()
    for arm, runs in d["arms"].items():
        for r in runs:
            for a in r.get("attempts", []):
                text = a.get("text", "") if isinstance(a, dict) else str(a)
                v = check(r["kind"], r["n"], text)
                if not v["valid"] or v["size"] <= r["law"]:
                    continue
                s = sorted(int(x) for x in text.rsplit("SET:", 1)[1].replace(",", " ").split() if x.isdigit())
                key = (d.get("model"), r["kind"], r["n"], tuple(s))
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"date": date, "model": d.get("model"), "arm": arm, "kind": r["kind"], "n": r["n"],
                             "law": r["law"], "size": v["size"], "best_known": r.get("true"),
                             "open": r.get("true") is None or v["size"] > r["true"], "set": s, "source": os.path.basename(path)})

rows.sort(key=lambda x: (x["date"], x["model"] or "", x["kind"], x["n"], -x["size"]))
with open("data/gaps.jsonl", "w") as f:
    for x in rows:
        f.write(json.dumps(x) + "\n")
by = {}
for x in rows:
    by[(x["model"], x["arm"])] = by.get((x["model"], x["arm"]), 0) + 1
print(len(rows), "distinct gaps;", sum(x["open"] for x in rows), "past the best known")
for k, v in sorted(by.items(), key=lambda kv: str(kv)):
    print(f"  {k[0]} {k[1]}: {v}")
