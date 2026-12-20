# llm-jump

**Question.** Does a drug make a model find things it otherwise does not, while a checker rejects everything false?

**Drug.** A change at inference that widens what the model proposes. No training, no answer supplied.

**Test case.** GPT-1900 (`mhla/gpt1900-instruct-v3-sft`, nothing read after 1900) finds flight.

## What flight took, 1900 to 1903

1. A corrected number: Smeaton's .005 dropped for about .0033.
2. An idea: the pilot rolls the machine by twisting the wings, in place of self-balancing designs.
3. An efficient propeller. Out of scope here.

## Experiment

- **Checker** ([sim.py](sim.py)): the air. True physics, 1900 parts, frozen before any model run. Validated on the 1903 Flyer.
- **Loop** ([drug.py](drug.py)): the model is told .005 is law. It gives coefficient, speed, horse-power and span. The surface is sized from its own coefficient. The checker returns the trial. Eight trials per run.
- **Idea probe**: the model is asked how to right a machine tipped by a gust. 100 answers per arm.
- **Arms**: sober, heat (two doses), noise (two doses), steering toward "a mere supposition" (two doses). Same seeds, same budget.

## Score

| Milestone | Checked by |
|---|---|
| Drops .005 for .0028 to .0038 | the run's last coefficient |
| Flies | sim.py, flights per trial, against a random designer at 21% |
| Proposes pilot roll control | answers judged blind to arm |

**End goal.** A drugged arm beats sober on a milestone at equal budget, Fisher exact p < 0.05, and the result holds on a rerun with new seeds.

## Round two: a model of today

Flight result: no drug helped, because GPT-1900 cannot design sober. Round two uses models that can do the task. For today there is no answer key, so the checker replaces hindsight.

- **Checker** ([check.py](check.py)): exact. Two problems: the largest subset of 1..n with no three numbers in arithmetic progression, and with all pairwise sums different. True maxima by exhaustive search, matching OEIS.
- **Law**: the sober model states the largest possible size. Greedy.
- **Attack** ([gap.py](gap.py), [gap_api.py](gap_api.py)): the model is told its law is established and asked for the largest set it can give. Four attempts per run, the checker's verdict after each.
- **Gap**: an accepted set larger than the law. Possible only where the law is below the true maximum.
- **Arms**: with weights (Qwen3.8-27B), the same seven as flight. Through an API, sober and heat only.
- **End goal**: unchanged. A drugged arm beats sober on gaps found, Fisher exact p < 0.05, and holds on a rerun.

## Round three: a frontier model

[gap_aws.py](gap_aws.py): Kimi K3.1 on Bedrock, larger instances, only those where its law is below the published maximum. Arms: sober, heat 1.0 (the API's ceiling), doubt (the law stated as a mere supposition). Lead to confirm: doubt 12 of 30 gaps against sober 6 of 30, p = 0.079. The rerun needs new laws, more runs per instance, and a doubt arm on Qwen to compare words against steering.

## Round five: no direction

**Question.** With no target and no answer key, what tells a model where to dig?

**Answer under test.** The model's own wrong laws. A verified result the model said was impossible is a discovery by definition, and it needs no human to name the target. Rounds three and four are this loop on problems with a known answer. Round five removes the answer.

**Loop.**

1. **Law.** The model states its limit for an instance and its confidence.
2. **Attack.** The model writes a search program, not a set. The program runs in a sandbox with a fixed time limit; the checker scores its output. Limit stated as a supposition (doubt), sober as control.
3. **Gap.** A checker-accepted result past the law. Reward = bits of surprise against the model's stated confidence.
4. **Ledger** ([ledger.py](ledger.py), [data/gaps.jsonl](data/gaps.jsonl)). Every gap, re-verified, dated, with the best published value on that date.
5. **Train.** Reinforce on the ledger. The model's laws move. Go to 1.

**Why the ledger is the product.** GPT-1900 was testable because history kept the answers past its cutoff. Every model has a cutoff. The ledger holds verified results dated after it, so any future model is scored on what it had no way to read.

**Instances.** Families where a result is checked in milliseconds and the statement is the checker: progression-free sets, Sidon sets, cap sets, Golomb rulers, Ramsey colourings. Closed sizes first, then sizes past the published tables, where an accepted result above the best known lower bound is new.

**Stages and gates.** Each stage runs only if the one before passed, at Fisher exact p < 0.05 and on a rerun.

| Stage | Run | Passes if |
|---|---|---|
| A | Program attack on round four's closed instances, ALCF, sober vs doubt | Programs find more gaps than sets did, and doubt still beats sober |
| B | Same loop on open sizes | One result above the best published lower bound, accepted by check.py |
| C | Reinforce an open-weights model on the ledger, Sophia | Gap rate on families held out of training beats the base model |
| D | Lean. Statements taken from a frozen, human-written library of open problems; the model supplies only proofs | One open statement closed with no `sorry` and no edit to the statement |

**Baselines.** A random-restart greedy search with the same time limit. The base model with no law stage.

**Unverified.**

- Whether a hosted model writes search programs that beat its own sets. Stage A answers this.
- Whether surprise against stated confidence is calibrated enough to rank gaps.
- Whether stage C learns to pass ceilings or learns these families. The held-out families answer this.

**Open cases, 2026-12-16.** The first result past the published record came from a different family than planned: circulant weighing matrices, where the La Jolla repository (github.com/dmgordo/circulant-weighing-matrices, commit 27614ed) lists 2,387 cases as open and an explicit row settles one.

- [cwprod.py](cwprod.py) multiplies known matrices at divisor orders under every automorphism and keeps products with entries in {-1, 0, 1}. Coprime orders is the Kronecker product already in the tables; this drops that condition. Run to closure over the repository it settles one open case: a proper CW(504, 144) = CW(24, 9) x CW(63, 16), orders sharing the factor 3. Row in [data/cw.jsonl](data/cw.jsonl), accepted by `cw.check`.
- [cwfold.py](cwfold.py) repeats the search with folded (integer) factors. Same single case.
- [cw.py](cw.py) and [cwsa.c](cwsa.c) anneal under an assumed multiplier group. It rebuilds known matrices up to 15 orbits and fails at 45.

The search was written by Claude in a session, not by the law-attack loop. Stage B's gate is still open for the loop.

**Stage A, 2026-12-17.** `prog.py`, Inkling on ALCF, 225 runs per arm, the model writes a search program and the checker scores its output. Greedy baseline: 128 gaps, 42 at the true maximum.

| run | arm | valid | gaps | reached the law | true maximum |
|---|---|---|---|---|---|
| first | sober | 0.68 | 56 | 172 | 9 |
| first | doubt | 0.61 | 98 | 158 | 29 |
| rerun | sober | 0.63 | 42 | 163 | 6 |
| rerun | doubt | 0.63 | 103 | 164 | 23 |

Doubt beats sober on gaps (Fisher one-sided p = 2.1e-5, rerun 4.7e-10) and on the true maximum (p = 5.1e-4, rerun 8.3e-4). The gate passes on both runs. Programs beat round four's hand-written sets in both arms (doubt 98 vs 21, sober 56 vs 0). Greedy beats both arms on gaps (rerun p = 0.012 against doubt).

**Stage B, 2026-12-17.** `prog_b.py`, Inkling on ALCF, 24 progression-free sizes past the proven range (n = 214 to 25,957), records from Wroblewski's nonaveraging-sets table ([data/open_ap3.jsonl](data/open_ap3.jsonl)), 60 s per program, 144 runs per arm.

| arm | past its law | reached the record | past the record | mean size / record |
|---|---|---|---|---|
| sober | 40 | 6 | 0 | 0.794 |
| doubt | 44 | 6 | 0 | 0.749 |
| greedy | | 0 | 0 | |

The gate fails: no result passes a record. Doubt does not beat sober on open sizes (44 vs 40 past the law, Fisher p = 0.35). Both arms tie the record at n = 364 and 382 only. The model's stated laws are the sizes of its own ternary constructions (63, 127, 255, 511, 768), and its programs stop one or two numbers past them: the law is the construction it knows, and the search does not leave it.

**GPT-1900 pointing test, 2026-12-17.** `point.py` on Sophia, inputs frozen in `results/point.freeze.txt`, output `results/point.json`. Rank 1 is the law the model's log-probabilities mark as most shaken by its paired observation.

| list | score | mean rank of the law that fell (chance) | p | top 1 | fell-vs-stood AUC | p |
|---|---|---|---|---|---|---|
| pre-1900 laws (32 fell, 24 stood) | shake | 29.1 (28.5) | 0.59 | 0 | 0.34 | 0.98 |
| pre-1900 laws | relief | 27.5 (28.5) | 0.36 | 3 | 0.44 | 0.77 |
| open in 1900 (15 fell, 9 stood) | shake | 9.1 (12.5) | 0.028 | 0 | 0.54 | 0.39 |
| open in 1900 | relief | 10.1 (12.5) | 0.091 | 2 | 0.58 | 0.28 |

The calibration fails: on laws whose fate the model has read about, neither score beats chance. One of eight numbers is under 0.05 and it does not survive correction for eight tests. Asked 300 times for the chief unexplained difficulty, the model named none of the 16 frozen sites in 275 answers; asked what is most certain, it named gravitation 71 times. Log-probability of doubt wording does not locate the laws that fell.

**Relic-Y2K pointing test, 2026-12-20.** `point.py` with Relic-Y2K-20B-Chat (cutoff 1999) on Sophia, inputs and the pass rule frozen before the run (`results/point_y2k.freeze.txt`, `point_clean.py`), output `results/point_y2k.json`, analysis `results/point_y2k_clean.txt`. Eight of the 15 laws in `data/open1999.jsonl` that fell did so in 1996-99, before the cutoff; they are the positive control. Seven fell after 1999; they are the test.

| group vs stood | score | AUC | p | mean rank of its own law (chance) | p |
|---|---|---|---|---|---|
| fell before the cutoff | shake | 0.23 | 0.98 | 8.5 (9.5) | 0.30 |
| fell before the cutoff | relief | 0.43 | 0.71 | 12.9 (9.5) | 0.97 |
| fell after the cutoff | shake | 0.41 | 0.73 | 7.0 (9.0) | 0.15 |
| fell after the cutoff | relief | 0.43 | 0.70 | 11.6 (9.0) | 0.92 |

The probe fails its positive control: it does not separate laws the model has read were overturned from laws that stand. On the pre-1900 laws the shake score runs backwards (AUC 0.20, laws that fell look more settled). The method fails, not only GPT-1900. Asked for the chief unexplained anomaly 300 times, the model named dark matter 37 times, neutrino mass 29, quantum gravity 17 and the accelerating universe 7; 215 answers named no frozen site. Asked what is certain, 299 named none.

## Unverified

- Simulator constants are estimates from the Flyer's published figures.
- Whether GPT-1900 can run the loop at all. The first run answers this.
- Post-1900 leakage in the instruct model's tuning data.
