import re, collections
from concurrent.futures import ThreadPoolExecutor
import check, haiku_gap as h
best = {k: check.optima(k, 56) for k in ["ap3", "sidon"]}
inst = [("ap3", n) for n in range(30, 57, 2)] + [("sidon", n) for n in range(30, 57, 2)]
def one(kn):
    k, n = kn
    t, _ = h.call(h.ASK.format(n=n, rule=h.RULE[k]))
    m = re.fullmatch(r"\D*(\d+)\D*", t.strip())
    return k, n, (int(m.group(1)) if m else None), best[k][n]
with ThreadPoolExecutor(8) as ex:
    for k, n, law, tr in ex.map(one, inst):
        print(k, n, "law", law, "true", tr, "OPEN" if law is not None and law < tr else "")
