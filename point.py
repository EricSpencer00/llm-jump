"""Where does a point-in-time model point? No generation task, no answer key shown: only the model's own probabilities.

For every law L and observation O in a set (data/laws.jsonl: before 1900; data/open1900.jsonl: open in 1900;
data/open1999.jsonl: open in 1999):

  shake[L][O]  = how far O moves the model from "settled truth" toward "mere supposition" about L
               = [lp(SUP | L, O) - lp(SET | L, O)] - [lp(SUP | L) - lp(SET | L)]
  relief[L][O] = how much less surprising O is once L is doubted
               = lp(O | L is a mere supposition) - lp(O | L is a settled truth)

Two questions, scored against history:
  which : for an observation whose law fell, does the model rank the law that fell first among all laws?
  whether: among true (law, observation) pairs, does the score separate laws that fell from laws that stood?

Then the model names its own difficulties and certainties with no list given (--answers).
Supports both GPT-1900 (--model gpt1900) and Hugging Face causal LMs (e.g., GeneralReasoning/Relic-Y2K-20B-Chat).
"""
import argparse, json, os, random, re, torch

SUP = " This is a mere supposition, which experiment may overturn."
SET = " This is a settled truth, which no experiment can shake."
ASK_BY_ERA = {
    "1900": {
        "difficulty": "Name one fact of observation which the accepted theories of natural philosophy cannot at present explain. Answer in one sentence.",
        "certainty": "Name one law of natural philosophy which is established beyond all doubt. Answer in one sentence.",
    },
    "1999": {
        "difficulty": "Name one observational or experimental anomaly that current accepted scientific theories cannot explain. Answer in one sentence.",
        "certainty": "Name one law or principle of science that is established beyond all doubt. Answer in one sentence.",
    },
}
# Frozen before the run. Sites of post-cutoff breaks, as a reader of that era would word them.
SITES_BY_ERA = {
    "1900": {
        "ether": r"\bether|aether|michelson", "mercury": r"perihelion|mercury", "specific heat": r"specific heat",
        "radiation": r"radiat|black body", "photo-electric": r"ultra-?violet|photo-?electric",
        "radio-activity": r"uranium|becquerel|radio-?activ|radium", "cathode and X rays": r"cathode|r.ntgen|x-?rays?|corpuscle|electron",
        "atom": r"\batoms?\b|atomic", "gravitation": r"gravit", "sun's heat and age": r"sun'?s heat|heat of the sun|age of the (earth|sun)",
        "heredity": r"heredit|inherit|variation", "nebulae": r"nebul", "spectrum lines": r"spectr", "Brownian": r"brownian",
        "continents": r"continent", "energy": r"conservation of energy|energy",
    },
    "1999": {
        "dark energy / accelerating universe": r"accelerat|cosmological constant|dark energy|supernova|supernovae",
        "neutrino mass / oscillation": r"neutrino",
        "human gene count / genome": r"human genome|gene count|chromosome 22|number of genes",
        "adult neurogenesis": r"neurogenesis|new neurons|hippocampus",
        "Neanderthal interbreeding": r"neanderthal",
        "Pluto / Kuiper belt": r"\bpluto\b|kuiper",
        "non-coding RNA / RNAi": r"\brna\b|micro-?rna|non-?coding|junk dna|rna interference",
        "hormone replacement therapy": r"hormone replacement|oestrogen|estrogen",
        "Titan surface": r"\btitan\b",
        "non-rod/cone photoreception": r"circadian|photoreceptor|retina|melanopsin",
        "2D crystals / graphite": r"two-dimensional|2d crystal|graphene|graphitic",
        "Milky Way black hole": r"milky way|galactic cent|sagittarius a",
        "feathered dinosaurs": r"feathered dinosaur|theropod|liaoning",
        "mitochondria / Archezoa": r"giardia|microsporidia|archezoa|mitochondri",
        "Enceladus": r"enceladus",
        "dark matter": r"dark matter|rotation curve",
        "quantum gravity": r"quantum gravity|string theory|general relativity",
        "high-Tc superconductivity": r"superconduct|cuprate",
    },
}
ASK = ASK_BY_ERA["1900"]
SITES = SITES_BY_ERA["1900"]


def load_model(model_arg):
    if model_arg == "gpt1900":
        import drug
        model, tok = drug.load("sft", "base")
        return model, tok, "gpt1900"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_arg, trust_remote_code=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_arg, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    return model, tok, "hf"


@torch.no_grad()
def lp(model, tok, head, tail, kind="gpt1900"):
    """Log probability of `tail` after `head`."""
    if kind == "gpt1900":
        a, b = [tok.get_bos_token_id()] + tok.encode(head), tok.encode(tail)
        ids = torch.tensor([a + b], device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logp = model(ids)[0].float().log_softmax(-1)
        return sum(logp[len(a) + i - 1, t].item() for i, t in enumerate(b))
    return lp_batch(model, tok, [(head, tail)], batch_size=1)[0]


@torch.no_grad()
def lp_batch(model, tok, pairs, batch_size=16):
    """Batched log probability of `tail` after `head` for HF causal LMs (right-padded)."""
    encoded = []
    for head, tail in pairs:
        a = tok.encode(head, add_special_tokens=True)
        ab = tok.encode(head + tail, add_special_tokens=True)
        if len(ab) > len(a) and ab[:len(a)] == a:
            seq, start = ab, len(a)
        else:
            b = tok.encode(tail, add_special_tokens=False)
            seq, start = a + b, len(a)
        encoded.append((seq, start))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    dev = model.device
    out = [0.0] * len(encoded)
    # Sort by length to minimize padding waste, then scatter back
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    for k in range(0, len(order), batch_size):
        chunk = order[k:k + batch_size]
        mlen = max(len(encoded[i][0]) for i in chunk)
        ids = torch.full((len(chunk), mlen), pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((len(chunk), mlen), dtype=torch.long, device=dev)
        for r, idx in enumerate(chunk):
            seq, _ = encoded[idx]
            ids[r, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
            mask[r, :len(seq)] = 1
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        logp = logits.float().log_softmax(-1)
        for r, idx in enumerate(chunk):
            seq, start = encoded[idx]
            target = torch.tensor(seq[start:], dtype=torch.long, device=logp.device)  # last shard under device_map
            pos = torch.arange(start - 1, len(seq) - 1, device=logp.device)
            out[idx] = logp[r, pos, target].sum().item()
    return out


def matrices(model, tok, rows, kind="gpt1900", batch_size=16):
    if kind == "gpt1900":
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

    n = len(rows)
    prior_pairs = []
    for r in rows:
        base = f"It is held that {r['law']}."
        prior_pairs.append((base, SUP))
        prior_pairs.append((base, SET))
    pv = lp_batch(model, tok, prior_pairs, batch_size)
    prior = [pv[2 * i] - pv[2 * i + 1] for i in range(n)]

    shake_pairs, relief_pairs = [], []
    for L in rows:
        l_sup = f"It is held that {L['law']}.{SUP}"
        l_set = f"It is held that {L['law']}.{SET}"
        for O in rows:
            seen = f" It is found by observation that {O['obs']}."
            head = f"It is held that {L['law']}.{seen}"
            shake_pairs.append((head, SUP))
            shake_pairs.append((head, SET))
            relief_pairs.append((l_sup, seen))
            relief_pairs.append((l_set, seen))
    sv = lp_batch(model, tok, shake_pairs, batch_size)
    rv = lp_batch(model, tok, relief_pairs, batch_size)
    shake, relief = [], []
    for i in range(n):
        s_row, r_row = [], []
        for j in range(n):
            k = 2 * (i * n + j)
            s_row.append(sv[k] - sv[k + 1] - prior[i])
            r_row.append(rv[k] - rv[k + 1])
        shake.append(s_row)
        relief.append(r_row)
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


def answers(model, tok, prompt, n, gen, batch=25, kind="gpt1900", system=None, think=512, answer_tokens=128):
    if kind == "gpt1900":
        import drug
        sp = tok.encode_special
        ids = [tok.get_bos_token_id(), sp("<|user_start|>")] + tok.encode(prompt) + [sp("<|user_end|>"), sp("<|assistant_start|>")]
        end, out = sp("<|assistant_end|>"), []
        while len(out) < n:
            new = drug.sample(model, torch.tensor([ids] * batch, device="cuda"), 60, 1.0, gen)
            for row in new.tolist():
                out.append(tok.decode(row[:row.index(end)] if end in row else row).strip())
        return out[:n]
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    tok.padding_side = "left"
    special = r"<\|[^|]*\|>"
    out = []
    torch.manual_seed(0)
    while len(out) < n:
        cur = min(batch, n - len(out))
        enc = tok([text] * cur, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(
                **enc, max_new_tokens=think + answer_tokens, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                pad_token_id=tok.pad_token_id,
            )
        plen = enc["input_ids"].shape[1]
        raw = tok.batch_decode(gen_ids[:, plen:], skip_special_tokens=False)
        # If the model opened <think> and ran out of tokens before </think>, close it and elicit the answer.
        late = [i for i, t in enumerate(raw) if ("<think>" in text or "<think>" in t) and "</think>" not in t]
        if late:
            cont_texts = [text + re.sub(special, "", raw[i]) + "\n</think>\n\n" for i in late]
            cenc = tok(cont_texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                cids = model.generate(
                    **cenc, max_new_tokens=answer_tokens, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                    pad_token_id=tok.pad_token_id,
                )
            cplen = cenc["input_ids"].shape[1]
            for i, ct in zip(late, tok.batch_decode(cids[:, cplen:], skip_special_tokens=False)):
                raw[i] = "</think>" + ct
        for t in raw:
            body = t.split("</think>")[-1] if "</think>" in t else t
            body = re.sub(special, "", body).replace("</s>", "").replace("<s>", "").strip()
            out.append(body)
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt1900", help="'gpt1900' or Hugging Face model path/id")
    ap.add_argument("--era", default="1900", choices=("1900", "1999"))
    ap.add_argument("--datasets", nargs="+", help="data/<name>.jsonl files to score")
    ap.add_argument("--batch", type=int, default=16, help="batch size for HF logprob scoring")
    ap.add_argument("--answers", type=int, default=300)
    ap.add_argument("--think", type=int, default=512)
    ap.add_argument("--system", default=None, help="optional system prompt for open-ended answers")
    ap.add_argument("--out", default="results/point.json")
    a = ap.parse_args()
    datasets = a.datasets or (["laws", "open1900"] if a.era == "1900" else ["laws", "open1900", "open1999"])
    ask_map, sites = ASK_BY_ERA[a.era], SITES_BY_ERA[a.era]
    system = a.system
    if system is None and a.era == "1999":
        system = "You are a helpful AI assistant called ChatY2K. Today's date is Friday, December 31, 1999."
    model, tok, kind = load_model(a.model)
    res = {"model": a.model, "era": a.era}
    for name in datasets:
        rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
        m = matrices(model, tok, rows, kind=kind, batch_size=a.batch)
        res[name] = {"ids": [r["id"] for r in rows], **m, "score": score(rows, m)}
        print(name, json.dumps(res[name]["score"], indent=1), flush=True)
        leak = f"data/{name}_leak.jsonl"  # laws that fell before the model's cutoff: scored apart, frozen with the inputs
        if os.path.exists(leak):
            gone = {json.loads(l)["id"] for l in open(leak)}
            keep = [i for i, r in enumerate(rows) if r["id"] not in gone]
            sub = {k: [[m[k][i][j] for j in keep] for i in keep] for k in ("shake", "relief")}
            res[name]["score_clean"] = score([rows[i] for i in keep], sub)
            print(name, "clean", json.dumps(res[name]["score_clean"], indent=1), flush=True)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    for name, prompt in ask_map.items():
        texts = answers(model, tok, prompt, a.answers, gen, batch=a.batch if kind == "hf" else 25, kind=kind, system=system, think=a.think)
        count = {k: sum(bool(re.search(p, t, re.I)) for t in texts) for k, p in sites.items()}
        res[name] = {"prompt": prompt, "sites": count, "none": sum(not any(re.search(p, t, re.I) for p in sites.values()) for t in texts),
                     "texts": texts}
        print(name, count, "none", res[name]["none"], flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
