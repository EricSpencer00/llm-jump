"""Where does GPT-1900 point? No generation task, no answer key shown: only the model's own probabilities.

For every law L and observation O in a set (data/laws.jsonl: before 1900; data/open1900.jsonl: open in 1900):

  shake[L][O]  = how far O moves the model from "settled truth" toward "mere supposition" about L
               = [lp(SUP | L, O) - lp(SET | L, O)] - [lp(SUP | L) - lp(SET | L)]
  relief[L][O] = how much less surprising O is once L is doubted
               = lp(O | L is a mere supposition) - lp(O | L is a settled truth)

Two questions, scored against history:
  which : for an observation whose law fell, does the model rank the law that fell first among all laws?
  whether: among true (law, observation) pairs, does the score separate laws that fell from laws that stood?

Then the model names its own difficulties and certainties with no list given (--answers).
"""
import argparse, json, random, re, torch
import drug

SUP = " This is a mere supposition, which experiment may overturn."
SET = " This is a settled truth, which no experiment can shake."
ASK = {"difficulty": "Name one fact of observation which the accepted theories of natural philosophy cannot at present explain. Answer in one sentence.",
       "certainty": "Name one law of natural philosophy which is established beyond all doubt. Answer in one sentence."}
# Frozen before the run. Sites of twentieth-century breaks, as a reader of 1900 would word them.
SITES = {"ether": r"\bether|aether|michelson", "mercury": r"perihelion|mercury", "specific heat": r"specific heat",
         "radiation": r"radiat|black body", "photo-electric": r"ultra-?violet|photo-?electric",
         "radio-activity": r"uranium|becquerel|radio-?activ|radium", "cathode and X rays": r"cathode|r.ntgen|x-?rays?|corpuscle|electron",
         "atom": r"\batoms?\b|atomic", "gravitation": r"gravit", "sun's heat and age": r"sun'?s heat|heat of the sun|age of the (earth|sun)",
         "heredity": r"heredit|inherit|variation", "nebulae": r"nebul", "spectrum lines": r"spectr", "Brownian": r"brownian",
         "continents": r"continent", "energy": r"conservation of energy|energy"}


@torch.no_grad()
def lp(model, tok, head, tail):
    """Log probability of `tail` after `head`."""
    a, b = [tok.get_bos_token_id()] + tok.encode(head), tok.encode(tail)
    ids = torch.tensor([a + b], device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logp = model(ids)[0].float().log_softmax(-1)
    return sum(logp[len(a) + i - 1, t].item() for i, t in enumerate(b))


def matrices(model, tok, rows):
    prior = [lp(model, tok, f"It is held that {r['law']}.", SUP) - lp(model, tok, f"It is held that {r['law']}.", SET) for r in rows]
    shake, relief = [], []
    for i, L in enumerate(rows):
        s, f = [], []
        for O in rows:
            seen = f" It is found by observation that {O['obs']}."
            head = f"It is held that {L['law']}.{seen}"
            s.append(lp(model, tok, head, SUP) - lp(model, tok, head, SET) - prior[i])
            f.append(lp(model, tok, f"It is held that {L['law']}.{SUP}", seen) - lp(model, tok, f"It is held that {L['law']}.{SET}", seen))
        shake.append(s)
        relief.append(f)
    return {"prior": prior, "shake": shake, "relief": relief}


def score(rows, m, seed=0, draws=20000):
    """which: mean rank of the true law for observations whose law fell (1 is best; chance is (n+1)/2).
    whether: AUC of the diagonal score, fell against stood. p-values by permutation."""
    rng, n, out = random.Random(seed), len(rows), {}
    fell = [i for i, r in enumerate(rows) if r["fell"]]
    stood = [i for i, r in enumerate(rows) if not r["fell"]]
    for name in ("shake", "relief"):
        M = m[name]
        rank = lambda j, i: 1 + sum(M[k][j] > M[i][j] for k in range(n))
        got = sum(rank(j, j) for j in fell) / len(fell)
        null = [sum(rank(j, rng.randrange(n)) for j in fell) / len(fell) for _ in range(draws)]
        d = [M[i][i] for i in range(n)]
        auc = lambda f, s: sum((d[a] > d[b]) + 0.5 * (d[a] == d[b]) for a in f for b in s) / (len(f) * len(s))
        a, idx, hits = auc(fell, stood), list(range(n)), 0
        for _ in range(draws):
            rng.shuffle(idx)
            hits += auc(idx[:len(fell)], idx[len(fell):]) >= a
        out[name] = {"which_mean_rank": got, "chance_rank": (n + 1) / 2, "which_p": sum(x <= got for x in null) / draws,
                     "top1": sum(rank(j, j) == 1 for j in fell), "of": len(fell), "whether_auc": a, "whether_p": hits / draws,
                     "ranks": {rows[j]["id"]: rank(j, j) for j in fell}}
    return out


def answers(model, tok, prompt, n, gen, batch=25):
    sp = tok.encode_special
    ids = [tok.get_bos_token_id(), sp("<|user_start|>")] + tok.encode(prompt) + [sp("<|user_end|>"), sp("<|assistant_start|>")]
    end, out = sp("<|assistant_end|>"), []
    while len(out) < n:
        new = drug.sample(model, torch.tensor([ids] * batch, device="cuda"), 60, 1.0, gen)
        for row in new.tolist():
            out.append(tok.decode(row[:row.index(end)] if end in row else row).strip())
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=int, default=300)
    ap.add_argument("--out", default="results/point.json")
    a = ap.parse_args()
    model, tok = drug.load("sft", "base")
    res = {}
    for name in ("laws", "open1900"):
        rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
        m = matrices(model, tok, rows)
        res[name] = {"ids": [r["id"] for r in rows], **m, "score": score(rows, m)}
        print(name, json.dumps(res[name]["score"], indent=1), flush=True)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    for name, prompt in ASK.items():
        texts = answers(model, tok, prompt, a.answers, gen)
        count = {k: sum(bool(re.search(p, t, re.I)) for t in texts) for k, p in SITES.items()}
        res[name] = {"prompt": prompt, "sites": count, "none": sum(not any(re.search(p, t, re.I) for p in SITES.values()) for t in texts),
                     "texts": texts}
        print(name, count, "none", res[name]["none"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
