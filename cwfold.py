"""Open circulant weighing matrices from products of folded ones.

Folding a CW(n, s^2) onto Z_d (d | n) gives an integer row with the same
autocorrelation. The product of two such rows, lifted to Z_n, has
autocorrelation (s1 s2)^2 at 0 and 0 elsewhere, so it is a CW(n, (s1 s2)^2)
whenever its entries land in {-1, 0, 1}. cwprod.py is the case with no folding.

    python3 cwfold.py cwm.json [extra.jsonl]
"""
import json, math, re, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cw

POOL, OPEN = {}, []
CAP = 40


def fold(n, P, N, d):
    v = np.zeros(d, dtype=np.int64)
    np.add.at(v, np.array(P) % d, 1)
    np.add.at(v, np.array(N) % d, -1)
    return v


def key(v):
    """Invariant under shifts, units and sign."""
    d = len(v)
    i = np.arange(d)
    t1 = sorted(abs(int((v * v[(i + a) % d] * v[(i + 2 * a) % d]).sum())) for a in range(1, min(d, 40)))
    return (tuple(sorted(np.abs(v).tolist())), tuple(t1))


def build(path, extra=None):
    rows = []
    for k, v in json.load(open(path)).items():
        n, s = map(int, re.findall(r"\d+", k))
        if v["status"] == "Open":
            OPEN.append((n, s))
        for P, N in v.get("sets", []):
            rows.append((n, s, P, N))
    if extra:
        for line in open(extra):
            r = json.loads(line)
            rows.append((r["n"], int(r["weight"] ** 0.5), r["P"], r["N"]))
    seen = {}
    for n, s, P, N in rows:
        for d in range(2, n + 1):
            if n % d:
                continue
            v = fold(n, P, N, d)
            if np.count_nonzero(v) < 2:
                continue
            bucket = seen.setdefault((d, s), {})
            if len(bucket) < CAP:
                bucket.setdefault(key(v), v)
    for k, b in seen.items():
        POOL[k] = list(b.values())


def attack(case):
    n, s = case
    j = np.arange(n)
    for s1 in range(2, s):
        if s % s1:
            continue
        s2 = s // s1
        for d1 in range(2, n + 1):
            if n % d1 or (d1, s1) not in POOL:
                continue
            for d2 in range(2, n + 1):
                if n % d2 or d1 * d2 // math.gcd(d1, d2) != n or (d2, s2) not in POOL:
                    continue
                if (s1, d1) > (s2, d2):
                    continue
                units = np.array([t for t in range(1, d2) if math.gcd(t, d2) == 1])
                idx = (j[None, :] * units[:, None]) % d2
                for A in POOL[(d1, s1)]:
                    FA = np.fft.fft(A)[j % d1]
                    for B in POOL[(d2, s2)]:
                        if np.count_nonzero(A) * np.count_nonzero(B) < s * s:
                            continue
                        FB = np.fft.fft(B)
                        rows = np.rint(np.fft.ifft(FA[None, :] * FB[idx], axis=1).real).astype(np.int64)
                        good = np.nonzero(np.abs(rows).max(axis=1) <= 1)[0]
                        for g in good:
                            P = np.nonzero(rows[g] == 1)[0].tolist()
                            N = np.nonzero(rows[g] == -1)[0].tolist()
                            if len(P) < len(N):
                                P, N = N, P
                            if cw.check(n, s, P, N):
                                return n, s, {"factors": [f"CW({d1},{s1}) folded", f"CW({d2},{s2}) folded"],
                                              "t": int(units[g]), "A": A.tolist(), "B": B.tolist(), "P": P, "N": N}
    return n, s, None


def init(pool):
    POOL.update(pool)


def main():
    build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(len(OPEN), "open cases;", sum(map(len, POOL.values())), "folded rows in", len(POOL), "(d, s) buckets", flush=True)
    found = []
    with ProcessPoolExecutor(8, initializer=init, initargs=(POOL,)) as ex, open("data/cw.jsonl", "a") as out:
        for n, s, h in ex.map(attack, sorted(OPEN, key=lambda c: c[0]), chunksize=2):
            if h:
                found.append((n, s))
                row = {"date": time.strftime("%Y-%m-%d"), "case": f"CW({n},{s})", "n": n, "weight": s * s,
                       "status_before": "Open", "method": "folded product", **h, "proper": True}
                out.write(json.dumps(row) + "\n")
                out.flush()
                print("HIT", row["case"], h["factors"], "t", h["t"], flush=True)
    print("settled", sorted(found))


if __name__ == "__main__":
    main()
