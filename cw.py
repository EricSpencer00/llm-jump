"""Open circulant weighing matrices: search and exact check.

A CW(n, s^2) is a row of n entries in {-1, 0, 1} with s^2 nonzeros whose
cyclic autocorrelation is 0 at every nonzero shift. The open cases come from
the La Jolla repository (github.com/dmgordo/circulant-weighing-matrices,
cwm.json, keys CW(n,s)). An explicit proper row settles a case.

    python3 cw.py test                 known cases, to prove the search works
    python3 cw.py run cwm.json         every open case
"""
import argparse, json, math, os, re, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from functools import reduce

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "cwsa")
OUT = os.path.join(HERE, "data", "cw.jsonl")


def check(n, s, P, N):
    """Exact. True only for a proper CW(n, s^2)."""
    row = [0] * n
    for i in P:
        row[i % n] += 1
    for i in N:
        row[i % n] -= 1
    support = sorted(set(P) | set(N))
    if len(support) != len(P) + len(N) or len(support) != s * s:
        return False
    if any(v not in (-1, 0, 1) for v in row):
        return False
    for d in range(1, n):
        if sum(row[i] * row[(i + d) % n] for i in support):
            return False
    return reduce(math.gcd, [i - support[0] for i in support], n) == 1


def group(n, gens):
    seen, todo = {1}, [1]
    while todo:
        x = todo.pop()
        for g in gens:
            y = x * g % n
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return seen


def orbits(n, gens):
    h = group(n, gens)
    return len({min(x * a % n for a in h) for x in range(n)})


def phi(d):
    return sum(1 for x in range(1, d + 1) if math.gcd(x, d) == 1)


def order(t, d):
    k, x = 1, t % d
    while x != 1 % d:
        x, k = x * t % d, k + 1
    return k


def candidates(n, s, lo=8, hi=90):
    """Multiplier groups to assume, most plausible first: primes of s, then any unit."""
    primes = [p for p in range(2, s + 1) if s % p == 0 and all(p % q for q in range(2, p)) and n % p]
    divs = [(d, phi(d)) for d in range(1, n + 1) if n % d == 0]
    out, seen = [], set()

    def add(gens):
        m = orbits(n, gens) if len(gens) > 1 else sum(f // order(gens[0], d) for d, f in divs)
        if not lo <= m <= hi:
            return
        h = frozenset(group(n, gens))
        if h not in seen:
            seen.add(h)
            out.append((list(gens), m))

    if primes:
        add(primes)
    for p in primes:
        add([p])
    mark = len(out)
    for t in range(2, n):
        if math.gcd(t, n) == 1:
            add([t])
            if primes:
                add(primes + [t])
    out[mark:] = sorted(out[mark:], key=lambda x: x[1])
    return out


def search(job):
    n, s, gens, iters, restarts, seed = job
    try:
        r = subprocess.run([BIN, str(n), str(s), str(seed), str(iters), str(restarts)] + [str(g) for g in gens],
                           capture_output=True, text=True, timeout=3600)
    except subprocess.TimeoutExpired:
        return n, s, gens, None, "timeout"
    best = re.findall(r"best (\d+)", r.stderr)
    if r.returncode:
        return n, s, gens, None, min(map(int, best)) if best else None
    P, N = ([int(x) for x in line.split()[1:]] for line in r.stdout.strip().splitlines())
    if sum(1 for _ in P) < sum(1 for _ in N):
        P, N = N, P
    return n, s, gens, (P, N), 0


def record(n, s, gens, P, N, status):
    ok = check(n, s, P, N)
    row = {"date": time.strftime("%Y-%m-%d"), "case": f"CW({n},{s})", "n": n, "weight": s * s, "status_before": status,
           "multipliers": gens, "P": P, "N": N, "proper": ok}
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["test", "run"])
    ap.add_argument("data", nargs="?")
    ap.add_argument("--iters", type=int, default=2_000_000)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--groups", type=int, default=6, help="multiplier groups tried per case")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--s", type=int, nargs="*")
    ap.add_argument("--hi", type=int, default=90)
    a = ap.parse_args()
    subprocess.run(["/usr/bin/cc", "-O3", "-o", BIN, os.path.join(HERE, "cwsa.c"), "-lm"], check=True)

    if a.mode == "test":
        known = [(13, 3, [3]), (31, 4, [2]), (71, 5, [5]), (87, 7, [7]), (133, 11, [11]), (183, 13, [13]), (62, 4, [1])]
        for n, s, gens in known:
            if gens == [1]:
                gens = candidates(n, s)[0][0]
            t = time.time()
            _, _, _, hit, best = search((n, s, gens, a.iters, a.restarts, 1))
            print(f"CW({n},{s}) mult {gens} orbits {orbits(n, gens)}:",
                  "found, check " + str(check(n, s, *hit)) if hit else f"none, best {best}", f"{time.time() - t:.1f}s")
        return

    data = json.load(open(a.data))
    jobs = []
    for key, v in data.items():
        if v["status"] != "Open":
            continue
        n, s = map(int, re.findall(r"\d+", key))
        if a.s and s not in a.s:
            continue
        for gens, m in candidates(n, s, hi=a.hi)[:a.groups]:
            jobs.append((n, s, gens, a.iters, a.restarts, 1))
    print(len(jobs), "searches", flush=True)
    done = set()
    with ProcessPoolExecutor(a.workers) as ex:
        for n, s, gens, hit, best in ex.map(search, jobs, chunksize=1):
            if hit:
                ok = record(n, s, gens, *hit, "Open")
                tag = "PROPER" if ok else "improper"
                if ok and (n, s) not in done:
                    done.add((n, s))
                print(f"HIT {tag} CW({n},{s}) mult {gens}", flush=True)
            else:
                print(f"CW({n},{s}) mult {gens} best {best}", flush=True)
    print("settled", sorted(done))


if __name__ == "__main__":
    main()
