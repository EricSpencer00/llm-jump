"""Open circulant weighing matrices from products of known ones.

If A is a CW(d1, s1^2) and B a CW(d2, s2^2) with d1, d2 dividing n, the product
A(x^(n/d1)) * B(x^(t n/d2)) in Z[Z_n] has autocorrelation (s1 s2)^2 at 0 and 0
elsewhere. It is a CW(n, (s1 s2)^2) when its coefficients stay in {-1, 0, 1}.
Coprime d1, d2 is the Kronecker product; this tries every pair and every unit t.

    python3 cwprod.py cwm.json
"""
import json, math, re, sys, time
from concurrent.futures import ProcessPoolExecutor
import cw

DATA = {}


def load(path):
    for key, v in json.load(open(path)).items():
        n, s = map(int, re.findall(r"\d+", key))
        DATA[(n, s)] = (v["status"], v.get("sets", []))


def product(n, A, d1, B, d2, t):
    f1, f2 = n // d1, n // d2
    row = {}
    for sa, part in ((1, A[0]), (-1, A[1])):
        for a in part:
            x = a * f1
            for sb, partb in ((sa, B[0]), (-sa, B[1])):
                for b in partb:
                    i = (x + b * t % d2 * f2) % n
                    if i in row:
                        return None
                    row[i] = sb
    return sorted(i for i, v in row.items() if v > 0), sorted(i for i, v in row.items() if v < 0)


def attack(case):
    """Up to CAP product rows for one (n, s), each from a different factor pair."""
    n, s = case
    hits = []
    cap = 1 if DATA[case][0] == "Open" else CAP
    divs = [d for d in range(2, n + 1) if n % d == 0]
    for s1 in range(2, int(s ** 0.5) + 1):
        if s % s1:
            continue
        s2 = s // s1
        for d1 in divs:
            As = DATA.get((d1, s1), ("", []))[1]
            if not As:
                continue
            for d2 in divs:
                if d1 * d2 // math.gcd(d1, d2) != n or (s1 == s2 and d2 < d1):
                    continue
                Bs = DATA.get((d2, s2), ("", []))[1]
                units = [t for t in range(1, d2) if math.gcd(t, d2) == 1]
                for A in As:
                    for B in Bs:
                        for t in units:
                            r = product(n, A, d1, B, d2, t)
                            if r and cw.check(n, s, *r):
                                hits.append({"factors": [f"CW({d1},{s1})", f"CW({d2},{s2})"], "t": t, "P": r[0], "N": r[1]})
                                break
                        if len(hits) >= cap:
                            return n, s, hits
    return n, s, hits


CAP = 4


def init(data):
    DATA.update(data)


def main():
    load(sys.argv[1])
    settled, rounds = set(), 0
    with open("data/cw.jsonl", "a") as out:
        while True:
            rounds += 1
            cases = sorted(k for k, v in DATA.items() if v[0] in ("Open", "Yes") and k not in settled and len(v[1]) < 12)
            print("round", rounds, len(cases), "cases", flush=True)
            grew = 0
            with ProcessPoolExecutor(8, initializer=init, initargs=(dict(DATA),)) as ex:
                results = list(ex.map(attack, cases, chunksize=4))
            for n, s, hits in results:
                status, sets = DATA[(n, s)]
                have = {(tuple(p), tuple(q)) for p, q in sets}
                for h in hits:
                    if (tuple(h["P"]), tuple(h["N"])) in have:
                        continue
                    have.add((tuple(h["P"]), tuple(h["N"])))
                    sets.append([h["P"], h["N"]])
                    grew += 1
                    if status == "Open" and (n, s) not in settled:
                        settled.add((n, s))
                        row = {"date": time.strftime("%Y-%m-%d"), "case": f"CW({n},{s})", "n": n, "weight": s * s,
                               "status_before": "Open", "method": "product", "round": rounds, **h, "proper": True}
                        out.write(json.dumps(row) + "\n")
                        out.flush()
                        print("HIT", row["case"], h["factors"], "t", h["t"], flush=True)
                DATA[(n, s)] = (status, sets)
            print("round", rounds, "new rows", grew, flush=True)
            if not grew or rounds >= 6:
                break
    print("settled", sorted(settled))


if __name__ == "__main__":
    main()
