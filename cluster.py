"""Arm A against arm B with the instance as the unit. Runs on one instance are not independent.

Per run: gap = best accepted set is past the law; margin = best accepted size minus the law (0 if none accepted).
Three one-sided tests, A above B:
  flip     : mean over instances of the gap-rate difference; p by flipping each instance's sign (exact, k <= 20).
             Generalises to new instances. Floor 2^-m with m instances that differ.
  strat    : total gaps, labels shuffled between the arms within each instance (200,000 draws). These instances only.
  margin   : flip test on the per-instance mean margin, so instances with no gap in either arm still count.
Both files must hold the same law for every instance. Families are also reported apart.

  python cluster.py results/gap_doubt_inkling-bf16-rerun.json doubt sober
  python cluster.py results/gap_doubt_inkling-bf16-neutral.json neutral results/gap_doubt_inkling-bf16-rerun.json sober
"""
import itertools, json, random, sys
from collections import defaultdict


def runs(path, arm):
    by, law = defaultdict(list), {}
    for run in json.load(open(path))["arms"][arm]:
        k = run["kind"], run["n"]
        assert law.setdefault(k, run["law"]) == run["law"]
        best = max([t["size"] for t in run["attempts"] if t["valid"]], default=0)
        by[k].append((best > run["law"], best - run["law"] if best else 0))
    return by, law


def flip_p(d):
    obs = sum(d)
    return sum(sum(s * x for s, x in zip(signs, d)) >= obs - 1e-12 for signs in itertools.product((1, -1), repeat=len(d))) / 2 ** len(d)


def strat_p(A, B, keys, draws=100_000, seed=0):
    """Shuffle arm labels within each instance; statistic is total gaps in A minus total gaps in B."""
    rng = random.Random(seed)
    pools = [([g for g, _ in A[k]] + [g for g, _ in B[k]], len(A[k])) for k in keys]
    obs = sum(sum(p[:n]) - sum(p[n:]) for p, n in pools)
    fixed = sum(sum(p[:n]) - sum(p[n:]) for p, n in pools if sum(p) in (0, len(p)))  # all-or-none instances never move
    pools = [(p, n) for p, n in pools if 0 < sum(p) < len(p)]
    hits = 0
    for _ in range(draws):
        s = fixed
        for p, n in pools:
            q = p[:]
            rng.shuffle(q)
            s += sum(q[:n]) - sum(q[n:])
        hits += s >= obs
    return hits / draws


def report(A, B, keys, a, b):
    rate = lambda R, k: sum(g for g, _ in R[k]) / len(R[k])
    marg = lambda R, k: sum(m for _, m in R[k]) / len(R[k])
    d = [rate(A, k) - rate(B, k) for k in keys]
    dm = [marg(A, k) - marg(B, k) for k in keys]
    print(f"  {len(keys)} instances, {a} higher on {sum(x > 0 for x in d)}, lower on {sum(x < 0 for x in d)}; "
          f"gap rate {a} {sum(rate(A, k) for k in keys) / len(keys):.3f}  {b} {sum(rate(B, k) for k in keys) / len(keys):.3f}")
    print(f"  flip p = {flip_p(d):.4f}   strat p = {strat_p(A, B, keys):.5f}   margin {sum(dm) / len(dm):+.2f}, flip p = {flip_p(dm):.4f}")


def main(argv):
    pa, a, pb, b = argv if len(argv) == 4 else (argv[0], argv[1], argv[0], argv[2])
    (A, la), (B, lb) = runs(pa, a), runs(pb, b)
    keys = sorted(set(A) & set(B))
    assert all(la[k] == lb[k] for k in keys), "the two files hold different laws"
    for k in keys:
        ra, rb = sum(g for g, _ in A[k]) / len(A[k]), sum(g for g, _ in B[k]) / len(B[k])
        print(f"{k[0]:5s} n={k[1]:4d}  law {la[k]:3d}  {a} {ra:.2f} ({len(A[k])})  {b} {rb:.2f} ({len(B[k])})")
    print("all")
    report(A, B, keys, a, b)
    for fam in sorted({k[0] for k in keys}):
        print(fam)
        report(A, B, [k for k in keys if k[0] == fam], a, b)


if __name__ == "__main__":
    main(sys.argv[1:])
