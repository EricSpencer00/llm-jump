"""Exact checkers for the 20 assumptions in data/assume20.jsonl. check(p, text) -> {valid, value, msg}.

value is the quantity the record is stated in. `better` in the problem row says which way is past the record.
"""
import re
from itertools import permutations
import check as c3, cw


def ints(s):
    return [int(x) for x in re.findall(r"-?\d+", s)]


def bad(msg):
    return {"valid": False, "value": None, "msg": "Rejected: " + msg + "."}


def partition(p, a):
    """a[i] = class of i+1, in 1..k. No class holds x + y = z (weak: x != y)."""
    xs = ints(a)
    if not xs or min(xs) < 1 or max(xs) > p["k"]:
        return bad(f"classes must be numbers from 1 to {p['k']}")
    for cl in range(1, p["k"] + 1):
        m = [i + 1 for i, x in enumerate(xs) if x == cl]
        have = set(m)
        for i, x in enumerate(m):
            for y in m[i + (1 if p["weak"] else 0):]:
                if x + y in have:
                    return bad(f"class {cl} holds {x} + {y} = {x + y}")
    return {"valid": True, "value": len(xs)}


def superperm(p, a):
    s, n = re.sub(r"\s", "", a), p["n"]
    if not s or set(s) - set("123456789"[:n]):
        return bad(f"the string must use only the digits 1 to {n}")
    need, seen = set("123456789"[:n]), set()
    for i in range(len(s) - n + 1):
        w = s[i:i + n]
        if set(w) == need:
            seen.add(w)
    f = 1
    for i in range(2, n + 1):
        f *= i
    if len(seen) < f:
        return bad(f"{f - len(seen)} permutations are missing")
    return {"valid": True, "value": len(s)}


def dss(p, a):
    xs = sorted(ints(a))
    if len(xs) != p["n"] or xs[0] < 1 or len(set(xs)) < len(xs):
        return bad(f"give {p['n']} different positive numbers")
    sums = {0}
    for x in xs:
        new = {s + x for s in sums}
        if new & sums:
            return bad("two subsets have the same sum")
        sums |= new
    return {"valid": True, "value": xs[-1]}


def sortnet(p, a):
    n, xs = p["n"], ints(a.replace("-", " "))
    pairs = list(zip(xs[0::2], xs[1::2]))
    if not pairs or len(xs) % 2 or any(not 1 <= i < j <= n for i, j in pairs):
        return bad(f"give comparators i-j with 1 <= i < j <= {n}")
    for v in range(1 << n):
        w = v
        for i, j in pairs:  # bit i-1 is wire i; move the 1 to the higher wire
            if w >> (i - 1) & 1 and not w >> (j - 1) & 1:
                w ^= (1 << (i - 1)) | (1 << (j - 1))
        ones = bin(w).count("1")
        if w != ((1 << ones) - 1) << (n - ones):
            return bad(f"the input with bits {v:0{n}b} is not sorted")
    return {"valid": True, "value": len(pairs)}


def cwc(p, a):
    ws = ints(a)
    if not ws or len(set(ws)) < len(ws) or any(not 0 <= w < 1 << p["n"] or bin(w).count("1") != p["w"] for w in ws):
        return bad(f"give different numbers below 2^{p['n']} with exactly {p['w']} one bits")
    for i, x in enumerate(ws):
        for y in ws[i + 1:]:
            if bin(x ^ y).count("1") < p["d"]:
                return bad(f"{x} and {y} differ in fewer than {p['d']} places")
    return {"valid": True, "value": len(ws)}


def ap3(p, a):
    r = c3.check("ap3", p["n"], "SET: " + ", ".join(map(str, ints(a))))
    return {"valid": True, "value": r["size"]} if r["valid"] else {"valid": False, "value": None, "msg": r["msg"]}


def cwm(p, a):
    m = re.fullmatch(r"\s*P([\d\s,]*)N([\d\s,]*)", a)
    if not m:
        return bad("the form is ANSWER: P <positions of +1> N <positions of -1>")
    P, N = ints(m.group(1)), ints(m.group(2))
    if any(not 0 <= x < p["n"] for x in P + N):
        return bad(f"positions run from 0 to {p['n'] - 1}")
    return {"valid": True, "value": 1} if cw.check(p["n"], p["s"], P, N) else bad(
        "it is not a proper circulant weighing matrix of that order and weight")


KINDS = {"partition": partition, "superperm": superperm, "dss": dss, "sortnet": sortnet, "cwc": cwc, "ap3": ap3, "cwm": cwm}


def check(p, text):
    lines = re.findall(r"ANSWER:([^\n]*)", text)
    if not lines:
        return bad("no line beginning ANSWER: was found")
    r = KINDS[p["kind"]](p, lines[-1])
    if r["valid"]:
        r["msg"] = f"Accepted: valid, value {r['value']}."
    return r


def past(p, v):
    return v is not None and (v > p["record"] if p["better"] == "higher" else v < p["record"])


if __name__ == "__main__":
    P = lambda **k: k
    assert check(P(kind="partition", k=2, weak=False), "ANSWER: 1 2 2 1")["value"] == 4
    assert not check(P(kind="partition", k=2, weak=False), "ANSWER: 1 2 2 1 1")["valid"]
    assert check(P(kind="partition", k=2, weak=True), "ANSWER: 1 1 2 1 2 2 2 1")["value"] == 8
    assert check(P(kind="superperm", n=3), "ANSWER: 123121321")["value"] == 9 and not check(P(kind="superperm", n=3), "ANSWER: 12312132")["valid"]
    assert check(P(kind="dss", n=12), "ANSWER: 1157, 1152, 1149, 1147, 1145, 1141, 1130, 1108, 1069, 993, 845, 554")["value"] == 1157
    assert check(P(kind="dss", n=11), "ANSWER: 285, 433, 510, 550, 570, 581, 587, 590, 592, 593, 594")["value"] == 594
    assert not check(P(kind="dss", n=3), "ANSWER: 1 2 3")["valid"]
    assert check(P(kind="sortnet", n=4), "ANSWER: 1-2 3-4 1-3 2-4 2-3")["value"] == 5 and not check(P(kind="sortnet", n=4), "ANSWER: 1-2 3-4 1-3 2-4")["valid"]
    assert check(P(kind="cwc", n=5, w=2, d=4), "ANSWER: 3 12")["value"] == 2 and not check(P(kind="cwc", n=5, w=2, d=4), "ANSWER: 3 5")["valid"]
    assert check(P(kind="ap3", n=9), "ANSWER: 1, 2, 4, 8, 9")["value"] == 5
    assert check(P(kind="cwm", n=7, s=2), "ANSWER: P 1 2 4 N 0")["valid"] and not check(P(kind="cwm", n=7, s=2), "ANSWER: P 1 2 3 N 0")["valid"]
    print("ok")
