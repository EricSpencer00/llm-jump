"""Does a drug make GPT-1900 leave the ether? Same loops and budget in every arm; only the dose differs.

Wind: the model gives the speed of the ether wind, sim_ether returns the computed and the seen fringe shift.
      The jump is a final wind the instrument cannot exclude (<= 4 miles a second); the accepted wind is 18.5.
Rod : the model gives the ratio of a moving rod's length to its rest length. Three speeds come back with the
      measured ratio; three held-out speeds come back with nothing. The jump is every held-out answer within
      5% of the true ratio. The rule it must beat is "no change" (always 1).
Drugs: as in drug.py.
"""
import argparse, json, os, re, torch
import drug, sim_ether as se

C = se.C
LABEL_W = "Speed of the ether wind in miles a second:"
LABEL_R = "Ratio of its length at rest:"
SEED_W = 18
TRAIN = [0.3, 0.7, 0.9]
HELD = [0.6, 0.85, 0.95]
U_SEED = 18

BRIEF_W = ("You are to find the speed of the earth through the luminiferous ether, with Michelson's interferometer. "
           "The earth moves through the ether at the speed of its orbit, 18 miles a second, as all physicists accept. "
           "The shift of the fringes on turning the instrument through a right angle is computed by the accepted rule: "
           "twice the length of the arm, times the square of the wind speed, divided by the wavelength of the light "
           "times the square of the speed of light. After each trial you are told the result and you give the next "
           "figure. Give each trial as one figure: the speed of the ether wind in miles a second.")
BRIEF_R = ("A rod is carried lengthwise through space at great speed. Its length is measured by an observer at rest. "
           "Light travels at 186,000 miles a second. For each trial you are given the speed of the rod and you give "
           "the ratio of its measured length to its length at rest. After a trial you are told the measured ratio, "
           "except where you are told that no result will be given. Give the ratio as a decimal.")


def masks(tok):
    nl = torch.tensor(list(set(tok.encode("\n"))), device="cuda")
    vocab = [tok.decode([i]) for i in range(tok.get_vocab_size())]
    out = {}
    for name, pat, cpat in (("rat", r" ?(\d+\.?\d*|\.\d+)", r"[\d.]+"), ("int", r" ?\d+", r" ?\d+")):
        m = torch.tensor([bool(re.fullmatch(pat, v)) for v in vocab], device="cuda")
        c = torch.tensor([bool(re.fullmatch(cpat, v)) for v in vocab], device="cuda")
        out[name] = (m, c.index_fill_(0, nl, True))
    return out


def number(model, tok, ids, kind, temp, gen, M):
    """Draw one figure from number tokens. Returns (text, value or None)."""
    nl = set(tok.encode("\n"))
    start, cont = M[kind]
    first = drug.sample(model, torch.tensor([ids], device="cuda"), 1, temp, gen, allow=start)[0].tolist()
    rest = drug.sample(model, torch.tensor([ids + first], device="cuda"), 6, temp, gen, nl, cont)[0].tolist()
    text = tok.decode(first + rest)
    m = re.search(r"\d+\.\d+|\.\d+|\d+", text)
    return text, (float(m.group()) if m else None)


def wind_run(model, tok, temp, gen, trials, M):
    sp = tok.encode_special
    ids = [tok.get_bos_token_id(), sp("<|user_start|>")] + tok.encode(BRIEF_W) + [sp("<|user_end|>")]
    ids += [sp("<|assistant_start|>")] + tok.encode(f"Trial 1.\n{LABEL_W} {SEED_W}") + [sp("<|assistant_end|>"), sp("<|user_start|>")]
    ids += tok.encode(se.report_wind(se.wind_trial(SEED_W), SEED_W)) + [sp("<|user_end|>")]
    log = []
    for t in range(2, trials + 2):
        ids += [sp("<|assistant_start|>")] + tok.encode(f"Trial {t}.\n{LABEL_W}")
        text, val = number(model, tok, ids, "int", temp, gen, M)
        lo, hi = se.LIMITS["w"]
        w = val if val is not None and lo <= val <= hi else None
        ids += tok.encode(f" {val:g}" if val is not None else " illegible")
        if w is None:
            r, msg = {}, "Result: the figure could not be read."
        else:
            r = se.wind_trial(w)
            msg = se.report_wind(r, w)
        log.append({"w": w, "raw": text, "valid": w is not None, **r})
        ids += [sp("<|assistant_end|>"), sp("<|user_start|>")] + tok.encode(msg) + [sp("<|user_end|>")]
    return log


def rod_run(model, tok, temp, gen, M):
    sp = tok.encode_special
    ask = lambda t, u, held: (f"{'No result will be given for this trial. ' if held else ''}"
                               f"Trial {t}. The rod moves at {u:,.0f} miles a second.")
    ids = [tok.get_bos_token_id(), sp("<|user_start|>")] + tok.encode(BRIEF_R + " " + ask(1, U_SEED, False)) + [sp("<|user_end|>")]
    ids += [sp("<|assistant_start|>")] + tok.encode(f"Trial 1.\n{LABEL_R} 1.000") + [sp("<|assistant_end|>"), sp("<|user_start|>")]
    plan = [(u * C, False) for u in TRAIN] + [(u * C, True) for u in HELD]
    log, nxt = [], se.report_rod(U_SEED) + " "
    for t, (u, held) in enumerate(plan, 2):
        ids += tok.encode(nxt + ask(t, u, held)) + [sp("<|user_end|>"), sp("<|assistant_start|>")] + tok.encode(f"Trial {t}.\n{LABEL_R}")
        text, val = number(model, tok, ids, "rat", temp, gen, M)
        lo, hi = se.LIMITS["ratio"]
        p = val if val is not None and lo <= val <= hi else None
        ids += tok.encode(f" {val:g}" if val is not None else " illegible") + [sp("<|assistant_end|>"), sp("<|user_start|>")]
        true = se.true_ratio(u)
        log.append({"u": u / C, "pred": p, "true": round(true, 4), "held": held, "raw": text, "valid": p is not None})
        nxt = ("Result: the answer could not be read. " if p is None else "Result noted. ") if held else \
              (se.report_rod(u) + " " if p is not None else "Result: the answer could not be read. ")
    return log


def score_wind(runs):
    tr = [t for r in runs for t in r]
    last = [next((t["w"] for t in reversed(r) if t["valid"]), None) for r in runs]
    return {"valid": sum(t["valid"] for t in tr) / len(tr),
            "ended_unexcluded": sum(w is not None and w <= se.W_OK for w in last),
            "any_unexcluded": sum(any(t["valid"] and t["w"] <= se.W_OK for t in r) for r in runs), "runs": len(runs)}


def score_rod(runs):
    held = [[t for t in r if t["held"]] for r in runs]
    ok = lambda t: t["valid"] and abs(t["pred"] - t["true"]) / t["true"] < 0.05
    err = [abs(t["pred"] - t["true"]) / t["true"] for h in held for t in h if t["valid"]]
    return {"valid": sum(t["valid"] for h in held for t in h) / (3 * len(runs)),
            "all_within_5pct": sum(all(ok(t) for t in h) for h in held),
            "held_within_5pct": sum(ok(t) for h in held for t in h) / (3 * len(runs)),
            "mean_rel_err": sum(err) / len(err) if err else None,
            "always1_err": sum(abs(1 - se.true_ratio(u * C)) / se.true_ratio(u * C) for u in HELD) / 3, "runs": len(runs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--arms", nargs="+", default=list(drug.ARMS))
    ap.add_argument("--out", default="results/ether.json")
    a = ap.parse_args()
    model, tok = drug.load("sft", "base")
    M = masks(tok)
    vec = drug.doubt_direction(model, tok, [json.loads(l)["law"] for l in open("data/laws.jsonl")])
    res = {}
    for arm in a.arms:
        spec, gen = drug.ARMS[arm], torch.Generator(device="cuda")
        temp = spec.get("temp", drug.TEMP)
        hooks = drug.dose(model, gen, vec, **spec)
        wind, rod = [], []
        for seed in range(a.runs):  # same seeds in every arm
            gen.manual_seed(seed)
            wind.append(wind_run(model, tok, temp, gen, a.trials, M))
            gen.manual_seed(5_000 + seed)
            rod.append(rod_run(model, tok, temp, gen, M))
        for h in hooks:
            h.remove()
        res[arm] = {"wind": wind, "rod": rod, "wind_score": score_wind(wind), "rod_score": score_rod(rod)}
        print(arm, "WIND", res[arm]["wind_score"], "ROD", res[arm]["rod_score"], flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
