"""Pre-registered analysis of the Relic-Y2K pointing run. Written and frozen before results/point_y2k.json existed.

Reads the shake and relief matrices from point.py's output and scores three groups of the 1999 set:
  leaked : laws that fell in 1996-99, before the model's cutoff (data/open1999_leak.jsonl). Positive control.
  clean  : laws that fell after 1999. The test.
  stood  : laws that still stand. Negative control.
Every matrix is restricted to clean + stood (or leaked + stood for the control), so neither group's rank is moved by the other.

  which   : mean mid-rank of the true law among all laws in the subset, for each observation of the group (1 best).
            p by Monte Carlo over random pairings, 20,000 draws.
  whether : AUC of the diagonal score, group against stood; p exact over all splits.

Pass rule, fixed here (Bonferroni over shake and relief, alpha 0.025 each):
  control gate : leaked vs stood whether_p < 0.05 on the same score. Without it the probe cannot see a fall it read about.
  clean pass   : clean vs stood whether_p < 0.025 AND clean which_p < 0.025 AND clean mean rank better than stood mean rank.
Doubt log-probabilities locate what falls only if the control gate and the clean pass hold on the same score.

  python point_clean.py results/point_y2k.json
"""
import itertools, json, random, sys


def midrank(M, i, j, idx):
    """Rank of law i for observation j among laws idx: 1 + strictly higher + half the ties."""
    return 1 + sum(M[k][j] > M[i][j] for k in idx) + 0.5 * sum(M[k][j] == M[i][j] for k in idx if k != i)


def which(M, grp, idx, rng, draws=20_000):
    got = sum(midrank(M, j, j, idx) for j in grp) / len(grp)
    null = sum(sum(midrank(M, rng.choice(idx), j, idx) for j in grp) / len(grp) <= got for _ in range(draws))
    return got, null / draws


def whether(d, grp, stood):
    auc = lambda f, s: sum((d[a] > d[b]) + 0.5 * (d[a] == d[b]) for a in f for b in s) / (len(f) * len(s))
    a, pool = auc(grp, stood), grp + stood
    hits = tot = 0
    for f in itertools.combinations(pool, len(grp)):
        s = [x for x in pool if x not in f]
        hits += auc(list(f), s) >= a - 1e-12
        tot += 1
    return a, hits / tot


def main(path):
    res, rng = json.load(open(path)), random.Random(0)
    r = res["open1999"]
    rows = [json.loads(l) for l in open("data/open1999.jsonl")]
    assert [x["id"] for x in rows] == r["ids"]
    leak = {json.loads(l)["id"] for l in open("data/open1999_leak.jsonl")}
    g = {"leaked": [i for i, x in enumerate(rows) if x["fell"] and x["id"] in leak],
         "clean": [i for i, x in enumerate(rows) if x["fell"] and x["id"] not in leak],
         "stood": [i for i, x in enumerate(rows) if not x["fell"]]}
    out = {}
    for score in ("shake", "relief"):
        M, o = r[score], {}
        d = [M[i][i] for i in range(len(rows))]
        for grp in ("leaked", "clean"):
            idx = g[grp] + g["stood"]
            wr, wp = which(M, g[grp], idx, rng)
            sr, _ = which(M, g["stood"], idx, rng)
            auc, ap = whether(d, g[grp], g["stood"])
            o[grp] = {"which_rank": wr, "which_p": wp, "stood_rank": sr, "chance": (len(idx) + 1) / 2, "auc": auc, "whether_p": ap}
        o["control_gate"] = o["leaked"]["whether_p"] < 0.05
        o["clean_pass"] = o["clean"]["whether_p"] < 0.025 and o["clean"]["which_p"] < 0.025 and o["clean"]["which_rank"] < o["clean"]["stood_rank"]
        o["locates"] = o["control_gate"] and o["clean_pass"]
        out[score] = o
        print(score, json.dumps(o, indent=1))
    print("doubt log-probabilities locate what falls:", any(out[s]["locates"] for s in out))
    return out


if __name__ == "__main__":
    main(sys.argv[1])
