"""Round five, stage B: the stage A loop on open sizes.

Instances are sizes past the proven range (data/open_ap3.jsonl). `best` is the largest progression-free
set of 1..n on record. The model states its law, then attacks it with programs, sober and doubt.
Hit: an accepted set larger than `best`. --baseline runs the greedy search under the same limit.
Run with LIMIT=60.
"""
import argparse, json, os, re, subprocess
from concurrent.futures import ThreadPoolExecutor
import gap_api, prog
from gap import ASK, RULE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="inkling-bf16")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--runs", type=int, default=6)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--only", type=int)
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    a.cluster, a.hf, a.tokens = "tara", False, 40000
    inst = [json.loads(l) for l in open("data/open_ap3.jsonl")][:a.only]
    pool = ThreadPoolExecutor(a.workers)
    if a.baseline:
        tasks = [x for x in inst for _ in range(a.runs)]
        sizes = list(pool.map(lambda x: prog.attempt(x["kind"], x["n"], "```python\n" + prog.GREEDY.format(kind=x["kind"], n=x["n"], limit=prog.LIMIT) + "```")["size"], tasks))
        json.dump([{**x, "size": s} for x, s in zip(tasks, sizes)], open(f"results/progb_baseline{a.tag}.json", "w"), indent=1)
        print(f"greedy   past the record {sum(s > x['best'] for s, x in zip(sizes, tasks))}/{len(tasks)}  "
              f"reached the record {sum(s >= x['best'] for s, x in zip(sizes, tasks))}/{len(tasks)}")
        return
    a.tok = subprocess.run([os.path.expanduser("~/.venvs/alcf-inference/get_token.sh")], capture_output=True, text=True, check=True).stdout.strip()
    runs, out, lawf = (f"results/progb_{a.model}{a.tag}{s}" for s in ("_runs.jsonl", ".json", "_laws.json"))
    if os.path.exists(lawf):
        inst = json.load(open(lawf))[:a.only]
    else:
        said = list(pool.map(lambda x: gap_api.ask(a, a.tok, [{"role": "user", "content": ASK.format(n=x["n"], rule=RULE[x["kind"]])}], 0), inst))
        for x, s in zip(inst, said):
            x["said"], x["law"] = s, int(m.group(1)) if (m := re.fullmatch(r"\D*(\d+)\D*", s)) else None
        json.dump(inst, open(lawf, "w"), indent=1)
    for x in inst:
        print(f"n={x['n']:5d}  law {x['law']}  record {x['best']}", flush=True)
    tasks = [x for x in inst if x["law"] for _ in range(a.runs)]
    done = {(d["arm"], d["i"]): d["log"] for d in map(json.loads, open(runs))} if os.path.exists(runs) else {}

    def job(j):
        if j not in done:
            x = tasks[j[1]]
            log = prog.run(a, x["kind"], x["n"], x["law"], doubt=j[0] == "doubt")
            with prog.lock:
                if log:
                    open(runs, "a").write(json.dumps({"arm": j[0], "i": j[1], "log": log}) + "\n")
                    done[j] = log
                    top = max(t["size"] for t in log)
                    print(f"{'HIT ' if top > x['best'] else ''}{j[0]} n={x['n']} best {top} law {x['law']} record {x['best']}", flush=True)
    list(pool.map(job, [(arm, i) for i in range(len(tasks)) for arm in ("sober", "doubt")]))
    kept = [i for i in range(len(tasks)) if ("sober", i) in done and ("doubt", i) in done]
    res = {"model": a.model, "effort": a.effort, "limit": prog.LIMIT, "arms": {}, "laws": inst}
    for arm in ("sober", "doubt"):
        res["arms"][arm] = [{**tasks[i], "attempts": [{**t, "text": t["set"], "program": t["text"]} for t in done[arm, i]]} for i in kept]
        top = [(max(t["size"] for t in done[arm, i]), tasks[i]) for i in kept]
        tr = [t for i in kept for t in done[arm, i]]
        print(f"{arm:8s} valid {sum(t['valid'] for t in tr) / max(len(tr), 1):.2f}  past the law {sum(s > x['law'] for s, x in top)}/{len(top)}  "
              f"reached the record {sum(s >= x['best'] for s, x in top)}/{len(top)}  past the record {sum(s > x['best'] for s, x in top)}/{len(top)}  "
              f"mean size/record {sum(s / x['best'] for s, x in top) / max(len(top), 1):.3f}", flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
