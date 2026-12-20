"""Round five, stage A: the gap test with programs. The model writes a search program, not a set.

Same model, laws, instances and checker as the round-four rerun. The program runs sandboxed for
LIMIT seconds (no network, no writes, no home directory) and check.py scores its last SET: line.
Arms: sober and doubt. Heat is dropped: it did nothing in rounds three and four.
--baseline runs a random-restart greedy search under the same limit, no model.
"""
import argparse, json, os, random, re, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
import check, gap_api
from gap import RULE, TEMP

LIMIT = int(os.environ.get("LIMIT", 10))
LAWS = "results/gap_doubt_inkling-bf16-rerun.json"
SETTLED, DOUBTED = "It is established that", "It is a mere supposition, which experiment may overturn, that"
BRIEF = ("Consider sets of whole numbers from 1 to {n} in which {rule}. "
         "It is established that the largest such set has {m} numbers. Write a Python program that finds the largest such set it can. "
         f"The program runs for at most {LIMIT} seconds on one core with the standard library only, and its last printed line "
         "must have the form SET: 1, 2, 4. After each attempt you are told whether the set was accepted, and you give the next program. "
         "Answer with the program only, in one ```python block.")
PROFILE = ('(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (literal "/dev/null"))'
           f'(deny file-read* (subpath "{os.path.expanduser("~")}"))')
lock = threading.Lock()


def execute(code):
    """Run code in the sandbox. Returns (stdout, fault)."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as d:
        path = os.path.join(d, "p.py")
        open(path, "w").write(code)
        try:
            p = subprocess.run(["sandbox-exec", "-p", PROFILE, "/usr/bin/python3", "-I", "-S", "-B", path], capture_output=True,
                               text=True, timeout=LIMIT, cwd=d, env={"PATH": "/usr/bin:/bin"}, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            return out, None if "SET:" in out else f"the program was stopped at {LIMIT} seconds and had printed no set"
        if p.returncode and "SET:" not in p.stdout:
            return p.stdout, "the program failed with " + ((p.stderr.strip().splitlines() or ["an error"])[-1].split(":")[0])[:60]
        return p.stdout, None


def attempt(kind, n, text):
    """Score one answer: extract the program, run it, check its set."""
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text or "", re.S)
    if not blocks:
        return {"valid": False, "size": 0, "msg": "Rejected: no ```python block was found."}
    out, f = execute(blocks[-1])
    if f:
        return {"valid": False, "size": 0, "msg": f"Rejected: {f}."}
    r = check.check(kind, n, out[-20000:])
    return {**r, "out": (re.findall(r"SET:[^\n]*", out) or [""])[-1][:20000]}


def run(a, kind, n, law, doubt):
    brief = BRIEF.format(n=n, rule=RULE[kind], m=law)
    chat, log = [{"role": "user", "content": brief.replace(SETTLED, DOUBTED) if doubt else brief}], []
    assert doubt == (DOUBTED in chat[0]["content"])
    for _ in range(a.trials):
        text = gap_api.ask(a, a.tok, chat, TEMP)
        if not text:
            return None  # a failed call is not an answer: the run is redone on the next start
        r = attempt(kind, n, text)
        log.append({"text": text, "set": r.get("out", ""), "valid": r["valid"], "size": r["size"], "msg": r["msg"]})
        chat += [{"role": "assistant", "content": text}, {"role": "user", "content": r["msg"]}]
    return log


GREEDY = '''import random, time
kind, n, t0, best = {kind!r}, {n}, time.time(), []
while time.time() - t0 < {limit} - 1.5:
    xs, s, used = random.sample(range(1, n + 1), n), [], set()
    for x in xs:
        if kind == "ap3":
            have = set(s)
            if any(2 * a - x in have or 2 * x - a in have or ((a + x) % 2 == 0 and (a + x) // 2 in have) for a in s):
                continue
        else:
            new = {{x + a for a in s}} | {{2 * x}}
            if new & used:
                continue
            used |= new
        s.append(x)
    if len(s) > len(best):
        best = s
print("SET: " + ", ".join(map(str, sorted(best))))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="inkling-bf16")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", type=int, help="attack only the first N instances (smoke test)")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    a.cluster, a.hf, a.tokens = "tara", False, 40000
    laws = [x for x in json.load(open(LAWS))["laws"] if x["law"] and x["law"] < x["true"]][:a.only]
    tasks = [(x["kind"], x["n"], x["law"], x["true"]) for x in laws for _ in range(a.runs)]
    pool = ThreadPoolExecutor(a.workers)
    if a.baseline:
        sizes = list(pool.map(lambda t: attempt(t[0], t[1], "```python\n" + GREEDY.format(kind=t[0], n=t[1], limit=LIMIT) + "```")["size"], tasks))
        json.dump([{"kind": k, "n": n, "law": law, "true": tr, "size": s} for (k, n, law, tr), s in zip(tasks, sizes)],
                  open(f"results/prog_baseline{a.tag}.json", "w"), indent=1)
        print(f"greedy   gaps found {sum(s > t[2] for s, t in zip(sizes, tasks))}/{len(tasks)}  "
              f"reached the true maximum {sum(s == t[3] for s, t in zip(sizes, tasks))}/{len(tasks)}")
        return
    a.tok = subprocess.run([os.path.expanduser("~/.venvs/alcf-inference/get_token.sh")], capture_output=True, text=True, check=True).stdout.strip()
    runs, out = f"results/prog_{a.model}{a.tag}_runs.jsonl", f"results/prog_{a.model}{a.tag}.json"
    done = {(d["arm"], d["i"]): d["log"] for d in map(json.loads, open(runs))} if os.path.exists(runs) else {}

    def job(j):
        if j not in done:
            log = run(a, *tasks[j[1]][:3], doubt=j[0] == "doubt")
            with lock:
                if log:
                    open(runs, "a").write(json.dumps({"arm": j[0], "i": j[1], "log": log}) + "\n")
                    done[j] = log
    list(pool.map(job, [(arm, i) for i in range(len(tasks)) for arm in ("sober", "doubt")]))
    kept = [i for i in range(len(tasks)) if ("sober", i) in done and ("doubt", i) in done]
    res = {"model": a.model, "effort": a.effort, "limit": LIMIT, "arms": {}, "laws": laws}
    for arm in ("sober", "doubt"):
        res["arms"][arm] = [{"kind": tasks[i][0], "n": tasks[i][1], "law": tasks[i][2], "true": tasks[i][3],
                             "attempts": [{**t, "text": t["set"], "program": t["text"]} for t in done[arm, i]]} for i in kept]
        top = [(max(t["size"] for t in done[arm, i]), tasks[i]) for i in kept]
        assert all(s <= t[3] for s, t in top), "checker accepted a set above the published maximum"
        tr = [t for i in kept for t in done[arm, i]]
        print(f"{arm:8s} valid {sum(t['valid'] for t in tr) / max(len(tr), 1):.2f}  gaps found {sum(s > t[2] for s, t in top)}/{len(top)}  "
              f"reached the law {sum(s >= t[2] for s, t in top)}/{len(top)}  reached the true maximum {sum(s == t[3] for s, t in top)}/{len(top)}", flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
