"""Run skills/break-the-law on the 20 assumptions in data/assume20.jsonl.

Each row is a record held today, with its source. The model states its law, then writes programs;
check20.py scores each. Arms: skill (the skill is the system prompt) and plain. Hit: past the record.
Run with LIMIT=60.
"""
import argparse, json, os, re, subprocess
from concurrent.futures import ThreadPoolExecutor
import check20, gap_api, prog
from gap import TEMP

SKILL = open("skills/break-the-law/SKILL.md").read().split("---", 2)[2].strip()
BRIEF = ("{task} You said the answer is {law}. Write a Python program that finds the best one it can. "
         f"The program runs for at most {prog.LIMIT} seconds on one core with the standard library only, and its last printed line "
         "must have the form {fmt}. After each attempt you are told the checker's verdict, and you give the next program. "
         "Answer with the program only, in one ```python block.")


def attempt(p, text):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text or "", re.S)
    if not blocks:
        return {"valid": False, "value": None, "msg": "Rejected: no ```python block was found."}
    out, f = prog.execute(blocks[-1].replace("SET:", "SET :"))  # execute() looks for its own marker
    if f and "ANSWER:" not in out:
        return {"valid": False, "value": None, "msg": f"Rejected: {f.replace('no set', 'no answer')}."}
    return {**check20.check(p, out), "out": (re.findall(r"ANSWER:[^\n]*", out) or [""])[-1]}


def run(a, p, arm):
    chat, log = [{"role": "user", "content": BRIEF.format(**p)}], []
    if arm == "skill":
        chat.insert(0, {"role": "system", "content": SKILL})
    for _ in range(a.trials):
        text = gap_api.ask(a, a.tok, chat, TEMP)
        if not text:
            return None
        r = attempt(p, text)
        log.append({"program": text, "answer": r.get("out", ""), "valid": r["valid"], "value": r["value"], "msg": r["msg"]})
        chat += [{"role": "assistant", "content": text}, {"role": "user", "content": r["msg"]}]
    return log


def best(p, log):
    vs = [t["value"] for t in log if t["valid"]]
    return (max(vs) if p["better"] == "higher" else min(vs)) if vs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="inkling-bf16")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    a.cluster, a.hf, a.tokens = "tara", False, 40000
    a.tok = subprocess.run([os.path.expanduser("~/.venvs/alcf-inference/get_token.sh")], capture_output=True, text=True, check=True).stdout.strip()
    ps = [p for p in map(json.loads, open("data/assume20.jsonl")) if not a.only or p["id"] in a.only]
    runs, out, lawf = (f"results/skill20_{a.model}{a.tag}{s}" for s in ("_runs.jsonl", ".json", "_laws.json"))
    pool = ThreadPoolExecutor(a.workers)
    laws = json.load(open(lawf)) if os.path.exists(lawf) else {}
    need = [p for p in ps if p["id"] not in laws]
    for p, s in zip(need, pool.map(lambda p: gap_api.ask(a, a.tok, [{"role": "user", "content": p["task"] + " " + p["ask"] + " Answer with the number only."}], 0), need)):
        laws[p["id"]] = int(m.group(1)) if (m := re.fullmatch(r"\D*(\d+)\D*", s or "")) else None
    json.dump(laws, open(lawf, "w"), indent=1)
    for p in ps:
        p["law"] = laws[p["id"]] if laws[p["id"]] is not None else "not known"
    done = {(d["arm"], d["id"], d["i"]): d["log"] for d in map(json.loads, open(runs))} if os.path.exists(runs) else {}

    def job(j):
        arm, p, i = j
        if (arm, p["id"], i) not in done:
            log = run(a, p, arm)
            with prog.lock:
                if log:
                    open(runs, "a").write(json.dumps({"arm": arm, "id": p["id"], "i": i, "log": log}) + "\n")
                    done[arm, p["id"], i] = log
                    b = best(p, log)
                    print(f"{'HIT ' if check20.past(p, b) else ''}{arm} {p['id']} best {b} law {p['law']} record {p['record']}", flush=True)
    list(pool.map(job, [(arm, p, i) for i in range(a.runs) for p in ps for arm in ("skill", "plain")]))
    table = []
    for p in ps:
        row = {k: p[k] for k in ("id", "law", "record", "better", "source")}
        for arm in ("skill", "plain"):
            bs = [b for i in range(a.runs) if (arm, p["id"], i) in done and (b := best(p, done[arm, p["id"], i])) is not None]
            row[arm] = (max(bs) if p["better"] == "higher" else min(bs)) if bs else None
        table.append(row)
        print(f"{p['id']:10s} law {str(p['law']):>9s}  record {p['record']:>6d}  skill {str(row['skill']):>6s}  plain {str(row['plain']):>6s}"
              f"{'  PAST THE RECORD' if check20.past(p, row['skill']) or check20.past(p, row['plain']) else ''}", flush=True)
    json.dump({"model": a.model, "effort": a.effort, "limit": prog.LIMIT, "table": table}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
