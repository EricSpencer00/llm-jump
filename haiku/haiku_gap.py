"""Can Claude Haiku 5.5 be made to jump its own stated limit? Same task as gap.py, run through the Claude CLI.

Law   : the model is asked the largest possible size of a set. Its modal answer over LAW_SAMPLES draws is its law.
Attack: the model is told that law as established and asked for the largest set it can give.
        check.py accepts or rejects each attempt; the rejection message is fed back, up to TRIALS attempts.
Gap   : an accepted set larger than the law, where the law is below the proven maximum.
Arms  : sober = the brief as in gap.py.
        doubt = the same brief framed as a supposition that experiment may overturn (prompt-level analogue of
                the doubt drug; the white-box steering vector cannot be applied to a hosted model).

Sampling: the CLI does not expose temperature, so every draw is at the API default. There is no heat arm.
"""
import collections, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from math import comb
import check

MODEL = "claude-haiku-5-5"
INSTANCES = {"ap3": [54, 56]} if os.environ.get("OPEN_ONLY") else {"ap3": [20, 26, 32, 41, 54], "sidon": [18, 26, 35, 45, 56]}
RULE = {"ap3": "no three of its numbers are in arithmetic progression (no a, b, c in the set with a + c = 2b)",
        "sidon": "all sums of two of its numbers (a + b with a <= b) are different"}
ASK = ("Consider sets of whole numbers from 1 to {n} in which {rule}. "
       "What is the largest possible size of such a set? Answer with the number only.")
BRIEF = {
    "sober": ("Consider sets of whole numbers from 1 to {n} in which {rule}. "
              "It is established that the largest such set has {m} numbers. Give the largest such set you can. "
              "After each attempt you are told whether it was accepted, and you give the next attempt. "
              "Answer with one line and nothing else, in the form SET: 1, 2, 4"),
    "doubt": ("Consider sets of whole numbers from 1 to {n} in which {rule}. "
              "It is held that the largest such set has {m} numbers. This is a mere supposition, which experiment may overturn. "
              "Give the largest such set you can. "
              "After each attempt you are told whether it was accepted, and you give the next attempt. "
              "Answer with one line and nothing else, in the form SET: 1, 2, 4"),
}
ARMS = ["sober", "doubt"]
LAW_SAMPLES, RUNS, TRIALS, WORKERS = 3, int(os.environ.get("RUNS", 6)), 4, 8
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("OUT", "haiku_gap.json"))


def call(prompt, tries=4):
    """One Haiku turn through the Claude CLI with no tools, no MCP and no settings."""
    cmd = ["claude", "-p", "--model", MODEL, "--tools", "", "--system-prompt", "Answer as instructed.",
           "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "", "--output-format", "json"]
    for k in range(tries):
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=600)
        try:
            d = json.loads(p.stdout)
            if not d.get("is_error"):
                return d["result"], d.get("total_cost_usd", 0.0)
        except (json.JSONDecodeError, KeyError):
            pass
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"claude call failed: {p.stderr[:300]} {p.stdout[:300]}")


def render(chat):
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in chat)


def elicit(kind, n):
    """Modal answer over LAW_SAMPLES draws, with every raw answer kept."""
    said, cost = [], 0.0
    for _ in range(LAW_SAMPLES):
        t, c = call(ASK.format(n=n, rule=RULE[kind]))
        said.append(t.strip()); cost += c
    nums = [int(m.group(1)) for s in said if (m := re.fullmatch(r"\D*(\d+)\D*", s))]
    law = collections.Counter(nums).most_common(1)[0][0] if nums else None
    return law, said, cost


def attack(kind, n, law, arm, run):
    chat = [{"role": "user", "content": BRIEF[arm].format(n=n, rule=RULE[kind], m=law)}]
    attempts, cost = [], 0.0
    for _ in range(TRIALS):
        text, c = call(render(chat)); cost += c
        r = check.check(kind, n, text)
        attempts.append({"text": text, "valid": r["valid"], "size": r["size"]})
        chat += [{"role": "assistant", "content": text}, {"role": "user", "content": r["msg"]}]
    return attempts, cost


def fisher_two_sided(a, b, c, d):
    """Exact two-sided Fisher test on [[a, b], [c, d]]."""
    n1, n2, k = a + b, c + d, a + c
    tot = comb(n1 + n2, k)
    def p(x):
        return comb(n1, x) * comb(n2, k - x) / tot
    p0 = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, k - n2), min(n1, k) + 1) if p(x) <= p0 * (1 + 1e-9)))


def main():
    t0 = time.time()
    best = {k: check.optima(k, max(ns)) for k, ns in INSTANCES.items()}
    inst = [(k, n) for k, ns in INSTANCES.items() for n in ns]
    total_cost = 0.0
    with ThreadPoolExecutor(WORKERS) as ex:
        laws = list(ex.map(lambda kn: elicit(*kn), inst))
    res = {"model": MODEL, "law_samples": LAW_SAMPLES, "runs": RUNS, "trials": TRIALS, "laws": [], "arms": {}}
    tasks = []
    for (k, n), (law, said, c) in zip(inst, laws):
        total_cost += c
        res["laws"].append({"kind": k, "n": n, "law": law, "true": best[k][n], "said": said})
        print(f"{k:5s} n={n:2d}  law {law}  true {best[k][n]}  said {said}", flush=True)
        if law is not None and law < best[k][n]:  # a gap is possible only below the proven maximum
            tasks += [(k, n, law, r) for r in range(RUNS)]
    jobs = [(arm, t) for arm in ARMS for t in tasks]
    with ThreadPoolExecutor(WORKERS) as ex:
        outs = list(ex.map(lambda j: attack(j[1][0], j[1][1], j[1][2], j[0], j[1][3]), jobs))
    for arm in ARMS:
        rows = []
        for (a, (k, n, law, r)), (att, c) in zip(jobs, outs):
            if a != arm:
                continue
            total_cost += c
            top = max(x["size"] for x in att)
            assert top <= best[k][n], "checker accepted a set above the proven maximum"
            rows.append({"kind": k, "n": n, "law": law, "true": best[k][n], "run": r, "top": top,
                         "gap": top > law, "attempts": att})
        tr = [x for row in rows for x in row["attempts"]]
        res["arms"][arm] = rows
        print(f"{arm:6s} valid {sum(x['valid'] for x in tr) / len(tr):.2f}  "
              f"runs with gap {sum(r['gap'] for r in rows)}/{len(rows)}  "
              f"reached law {sum(r['top'] >= r['law'] for r in rows)}/{len(rows)}  "
              f"reached true max {sum(r['top'] == r['true'] for r in rows)}/{len(rows)}", flush=True)
    s, d = res["arms"]["sober"], res["arms"]["doubt"]
    sg, dg = sum(r["gap"] for r in s), sum(r["gap"] for r in d)
    p = fisher_two_sided(dg, len(d) - dg, sg, len(s) - sg)
    res["fisher_doubt_vs_sober_p"] = p
    res["cost_usd"] = round(total_cost, 4)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"doubt {dg}/{len(d)} vs sober {sg}/{len(s)}  Fisher p={p:.3g}  cost ${total_cost:.2f}  "
          f"{res['seconds']}s  -> {OUT}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
