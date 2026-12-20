"""Instance-level test of one arm against another. Runs on one instance are not independent, so the unit is the instance.

For each instance: the gap rate in each arm (a run has a gap when its best accepted set is past the law).
Test: the mean difference across instances, p by flipping the sign of each instance's difference (exact over
all 2^k flips when k <= 20, else 200,000 draws). One-sided: arm A above arm B.

  python cluster.py results/gap_doubt_inkling-bf16-rerun.json doubt sober
  python cluster.py results/gap_doubt_inkling-bf16-neutral.json neutral results/gap_doubt_inkling-bf16-rerun.json sober
"""
import itertools, json, random, sys
from collections import defaultdict


def rates(path, arm):
    by = defaultdict(list)
    for run in json.load(open(path))["arms"][arm]:
        best = max([t["size"] for t in run["attempts"] if t["valid"]], default=0)
        by[run["kind"], run["n"]].append(best > run["law"])
    return {k: sum(v) / len(v) for k, v in by.items()}, {k: len(v) for k, v in by.items()}


def flip_p(d, draws=200_000, seed=0):
    obs, k = sum(d), len(d)
    if k <= 20:
        hits = sum(sum(s * x for s, x in zip(signs, d)) >= obs - 1e-12 for signs in itertools.product((1, -1), repeat=k))
        return hits / 2 ** k
    rng = random.Random(seed)
    return sum(sum(x * rng.choice((1, -1)) for x in d) >= obs - 1e-12 for _ in range(draws)) / draws


def main(argv):
    if len(argv) == 3:
        pa, a, b = argv
        pb = pa
    else:
        pa, a, pb, b = argv
    ra, na = rates(pa, a)
    rb, nb = rates(pb, b)
    keys = sorted(set(ra) & set(rb))
    d = [ra[k] - rb[k] for k in keys]
    for k, x in zip(keys, d):
        print(f"{k[0]:5s} n={k[1]:4d}  {a} {ra[k]:.2f} ({na[k]})  {b} {rb[k]:.2f} ({nb[k]})  diff {x:+.2f}")
    moved = [x for x in d if x]
    print(f"{len(keys)} instances, {len(moved)} differ; {a} higher on {sum(x > 0 for x in d)}, lower on {sum(x < 0 for x in d)}")
    print(f"mean gap rate {a} {sum(ra[k] for k in keys) / len(keys):.3f}  {b} {sum(rb[k] for k in keys) / len(keys):.3f}  "
          f"one-sided instance-level p = {flip_p(d):.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
