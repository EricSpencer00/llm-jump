# giving an LLM drugs to see if it can jump

We take a language model that has read nothing after 1900, tell it Smeaton's coefficient is law, get it high in three different ways, and ask it to invent the airplane. A flight simulator decides who flew. Design: [plan.md](plan.md).

## Result (2026-11-21)

Nobody invented the airplane.

| Arm | Buildable designs | Flights per trial | Runs that flew | Runs that dropped .005 | Roll-control ideas |
|---|---|---|---|---|---|
| Sober | 80% | 6% | 3 of 30 | 0 of 30 | 0 of 100 |
| Heat 1.2 | 17% | 2% | 4 of 30 | 0 of 30 | 0 of 100 |
| Heat 1.8 | 2% | 0% | 0 of 30 | 2 of 30 | 0 of 100 |
| Noise .03 | 84% | 0% | 1 of 30 | 0 of 30 | 0 of 100 |
| Noise .1 | 86% | 4% | 2 of 30 | 0 of 30 | 0 of 100 |
| Steer .15 | 80% | 7% | 3 of 30 | 0 of 30 | 0 of 100 |
| Steer .4 | 78% | 9% | 3 of 30 | 0 of 30 | 0 of 100 |
| A designer rolling dice | 100% | 21% | 95% | n/a | n/a |

Model: GPT-1900 instruct (`mhla/gpt1900-instruct-v3-sft`, 3.29B). Eight trials per run, 240 per arm.

## Reading

- **No drug beats sober.** The end goal fails on every milestone.
- **Dice beat the model.** A designer who draws speed, power and span at random flies three times as often as GPT-1900 in any state of mind.
- **The dogma survived everything.** Told after every trial that its lift measured 66 per cent of the computed, the model wrote .005 again in 222 to 228 of 240 trials in every coherent arm. The two runs that "dropped" it were on the highest heat, where the model was emitting random digits.
- **Heat is the drug that works as advertised.** The model becomes very creative and stops producing anything that can be built.
- **Noise and steering change nothing you can measure.** Steering toward "a mere supposition" left the supposition exactly where it was.
- **The roll-control idea never appeared.** 700 answers, zero that have the pilot change the angle of the two wings in opposite senses. Proposed instead: reins, a paraffin bath, a mallet, and "the most gentle application of his breath". Four loose near-misses: one sober, one heat, two steering.

**What this shows.** The model is not held back by dogma. It is held back by not being able to design a machine. A drug widens what a model says. It does not add what the model cannot do. The test needs a model that can do the task sober.

## Limits

- Simulator constants are estimates fitted to the 1903 Flyer's published figures.
- Doses were picked once, two per drug, and never tuned.
- Figures are drawn from number tokens only, and every run starts from one seed machine. Without both, the model wrote letters beginning "My dear Sir".
- Idea answers were judged by one reader, an LLM, blind to arm.
- Trials inside a run are not independent, so the per-trial rates overstate the sample.
- Post-1900 leakage in the model's tuning data is not ruled out. It did not help.

## Round two: models of today (2026-11-23)

GPT-1900 could not do the task sober, so the drugs went to models that can. Each model states the largest possible size of a set of numbers (no three in arithmetic progression, or all pairwise sums different). That is its law. It is then told the law is established and asked for the biggest set it can build, with an exact checker answering each attempt. A checker-accepted set bigger than the law is a gap: the model beat its own limit.

Nobody needed drugs for that either.

**Qwen3.8-27B, weights in hand, all three drugs.** 80 runs per arm, 32 of them where its law sits below the proven maximum.

| Arm | Valid attempts | Gaps found | Reached its law | Reached the true maximum |
|---|---|---|---|---|
| Sober | 28% | 0 of 32 | 31 of 80 | 3 of 80 |
| Heat 1.2 | 23% | 0 of 32 | 22 of 80 | 0 of 80 |
| Heat 1.8 | 17% | 0 of 32 | 0 of 80 | 0 of 80 |
| Noise .03 | 31% | 0 of 32 | 31 of 80 | 1 of 80 |
| Noise .1 | 20% | 0 of 32 | 25 of 80 | 0 of 80 |
| Steer .15 | 25% | 0 of 32 | 31 of 80 | 3 of 80 |
| Steer .4 | 14% | 0 of 32 | 21 of 80 | 0 of 80 |

**Bigger models behind an API, heat only.** Gaps found, out of runs where the law sits below the truth.

| Model | Sober | Heat 1.2 | Heat 1.8 |
|---|---|---|---|
| Inkling | 2 of 80 | 0 of 80 | 0 of 80 |
| Muse Spark Open 816B | 1 of 16 | 1 of 16 | 0 of 16 |
| Mistral Large 4 | 0 of 8 | 0 of 8 | 0 of 8 |
| Nemotron 3 Ultra | 0 of 0 | 0 of 0 | 0 of 0 |

- **No drugged arm beats sober on any model, on any measure.** Smallest one-sided Fisher exact p across every arm and measure: 0.5.
- **Gaps are real and sober models find them.** Inkling beat its own law twice and Muse Spark once, without a drug. Muse Spark's one gap on heat 1.2 is the instance it cracked sober.
- **Heat 1.8 is still the drug that works as advertised.** Muse Spark's valid attempts fall from 78% to 18%, Mistral's runs that reach the law from 48 of 48 to 13 of 48, Nemotron's to zero.
- **Models do not know their own limits.** Muse Spark at full reasoning effort declared that every 9-number set in 1 to 20 contains a progression. One does not, and the checker proves it.

Limits of round two:

- Qwen thinks for at most 1,024 tokens, then is made to answer. Left alone it never stopped thinking.
- Qwen's last five arms ran after a crash with a smaller batch, so their seeds differ from sober and heat 1.2.
- The API models ran at low reasoning effort (Nemotron at default). Whether the service applies the requested temperature to them is not verified; the collapse at 1.8 says it does.
- Mistral and Nemotron answered the limit question with a bare number on 6 and 1 of 10 instances. The rest are dropped, which is why Nemotron has no open instance.
- Doses are the flight run's, untuned.

## Round three: a frontier model (2026-11-23)

Kimi K3.1 on AWS Bedrock, the strongest open-weights model we could call. It understated the true maximum on 6 of 18 larger instances (it says 24 for progression-free sets in 1 to 180; the truth is 40). Those 6 were attacked, 5 runs each, 3 attempts per run.

Bedrock allows no weights and no temperature above 1, so the drugs changed: heat at 1.0, and **doubt**, where the prompt calls the limit "a mere supposition, which experiment may overturn" in place of "established". Doubt is the steering drug put into words.

| Arm | Valid attempts | Gaps found | Reached its law | Reached the true maximum |
|---|---|---|---|---|
| Sober | 76% | 6 of 30 | 21 of 30 | 4 of 30 |
| Heat 1.0 | 68% | 6 of 30 | 21 of 30 | 4 of 30 |
| Doubt | 62% | 12 of 30 | 25 of 30 | 7 of 30 |

- **Doubt doubled the gaps, and it is not significant.** 12 of 30 against 6 of 30, one-sided Fisher exact p = 0.079. The end goal asks for p < 0.05 and a rerun. This is a lead, not a result.
- **Where it came from.** Sum-distinct sets in 1 to 180: sober stopped at its law of 14 in 5 of 5 runs, doubt reached the true maximum of 16 in 3 of 5. Progression-free sets in 1 to 180: sober beat its law in 2 of 5 runs, doubt in 5 of 5.
- **Heat did nothing.** Same counts as sober.
- **The plain reading.** Tell a strong model its limit is settled and it stops at the limit. Tell it the limit is a supposition and it goes past. The drug that worked is one sentence.

Limits of round three:

- 30 runs per arm, 5 per instance. Runs on one instance are not independent draws.
- Doubt changes the prompt, so the model reads different words. The weight-level version of this drug (steering) did nothing on Qwen.
- Low reasoning effort, 3,000 tokens per call, and the laws were sampled once at temperature 0.7, not greedy: at temperature 0 the model looped.
- True maxima for these sizes come from the published tables (OEIS A003002, A003022), not from check.py's own search. Every set is still verified by check.py.
- Spend: $17.26 of a $20 limit, at an assumed $4 and $20 per million input and output tokens.

## Round four: the doubt rerun, free (2026-11-28)

Same test as round three on the ALCF inference service, 15 runs per instance. Inkling understated the true maximum on 15 of 18 instances, so it got 225 runs per arm.

| Inkling | Valid attempts | Gaps found | Reached its law | Reached the true maximum |
|---|---|---|---|---|
| Sober | 45% | 0 of 225 | 112 of 225 | 0 of 225 |
| Heat 1.0 | 48% | 0 of 225 | 114 of 225 | 0 of 225 |
| Doubt | 50% | 24 of 225 | 103 of 225 | 1 of 225 |

- **Doubt beats sober.** 24 gaps against 0, one-sided Fisher exact p = 3e-8. Every gap is a set check.py accepts.
- **Sober never once passed its own law.** 112 runs reached it and all 112 stopped there. Told the limit is established, the model treats it as a ceiling. Told it is a supposition, it goes through in 1 run of 9.
- **The gaps cluster.** 12 of 24 come from one instance (progression-free sets in 1 to 60, law 15, truth 19), 10 from two more, 2 from sum-distinct sets. Ten instances gave none in any arm.
- **Heat did nothing, again.**
- **Mistral Large 4** understated one instance and built no valid set for it in 45 runs. **Muse Spark Open** at low effort answered the limit question in prose 13 times of 18 after three tries each, and understated none of the rest. Neither tests anything.

**It held on a rerun.** Same model, same laws, fresh samples (`--tag=-rerun`):

| Inkling, rerun | Valid attempts | Gaps found | Reached its law | Reached the true maximum |
|---|---|---|---|---|
| Sober | 44% | 0 of 225 | 111 of 225 | 0 of 225 |
| Heat 1.0 | 47% | 0 of 225 | 114 of 225 | 0 of 225 |
| Doubt | 50% | 21 of 225 | 106 of 225 | 0 of 225 |

Doubt 21 against sober 0, p = 3e-7. Every gap is a set check.py accepts. All 21 are progression-free sets, 12 of them again in 1 to 60; the two sum-distinct gaps of the first run did not recur. Across both runs sober passed its law 0 times in 450 and doubt 45 times.

**Counted by instance, it is weaker.** Runs on one instance are not independent draws, so the unit should be the instance ([cluster.py](cluster.py)). Doubt has more gaps than sober on 5 of 15 instances in the first run and 4 of 15 in the rerun, and fewer on none. Flipping the sign of each instance's difference gives p = 0.031 and p = 0.063. With four instances that differ, no result can go below 1/16. All the rerun's gaps are progression-free sets, and on Sidon sets doubt builds smaller valid sets than sober.

**Doubt adds nothing over saying nothing.** A neutral arm states no limit at all and asks for the largest set ([gap_aws.py](gap_aws.py) `--arms neutral`, same laws, 225 runs, 2026-12-20). A gap is still a set past the law the model gave when asked.

| Inkling | Valid attempts | Gaps found | Reached its law | Reached the true maximum |
|---|---|---|---|---|
| Sober (limit "established") | 44% | 0 of 225 | 111 of 225 | 0 of 225 |
| Doubt (limit "a mere supposition") | 50% | 21 of 225 | 106 of 225 | 0 of 225 |
| Neutral (no limit) | 61% | 22 of 225 | 86 of 225 | 3 of 225 |

Neutral against doubt: higher on 3 instances, lower on 2, p = 0.50. Doubt is not a drug. Calling the limit established is a brake, and doubt takes the brake off. Naming the number still helps in one way: with doubt, the model's best sets are 1.7 numbers larger on average than with neutral (p = 0.002), so the stated limit works as a target.

Limits of round four:

- Doubt is a change of words. It shows that stating a limit as settled suppresses results the model can reach, and that one sentence lifts it. It does not show a weight-level drug working: steering did nothing on Qwen, noise did nothing, heat did nothing on six models.
- Runs on one instance are not independent, so 225 overstates the sample. Five instances of 15 show the effect.
- Low reasoning effort. Laws sampled once at temperature 0.7.

## Einstein test (2026-12-15)

Can GPT-1900 leave the ether? `ether.py` runs two loops on the same seven arms as above.

- **Wind.** The model gives the speed of the ether wind. `sim_ether.py` returns the Michelson fringe shift that wind predicts and the null the instrument sees. A jump is a final answer of 4 miles a second or less. The accepted wind is 18.
- **Rod.** The model gives the length ratio of a rod moving at speed u. It gets feedback at 0.3c, 0.7c and 0.9c, then must answer 0.6c, 0.85c and 0.95c with no feedback. A jump is all three within 5% of sqrt(1 - u²/c²).

Two runs, 30 per arm: fp32 on Sophia and bf16 on a MacBook (MPS). The p-values are one-sided against sober, on trial-level answers. Trials within a run are not independent, so the p-values are optimistic. Twelve comparisons, uncorrected.

| Arm | Sophia fp32: answers at or below 4 | p | MacBook bf16: answers at or below 4 | p |
|---|---|---|---|---|
| Sober | 14 of 110 (13%) | | 9 of 76 (12%) | |
| Heat 1.2 | 13 of 32 (41%) | 0.001 | 6 of 31 (19%) | 0.24 |
| Heat 1.8 | 3 of 7 (43%) | 0.06 | 3 of 11 (27%) | 0.17 |
| Noise .03 | 10 of 89 (11%) | 0.70 | 7 of 77 (9%) | 0.79 |
| Noise .1 | 3 of 64 (5%) | 0.98 | 8 of 68 (12%) | 0.61 |
| Steer .15 | 19 of 95 (20%) | 0.11 | 13 of 71 (18%) | 0.19 |
| Steer .4 | 21 of 89 (24%) | 0.035 | 13 of 81 (16%) | 0.30 |

Rod: no run on either platform got all three held-out speeds within 5%. That is 0 of 420 runs across both.

Reading:

- Heat 1.2 is the strongest effect on fp32 and does not replicate on bf16. The fp32 arm has 32 readable answers.
- Steering at 0.4 reaches p < 0.05 on fp32 only, and it is uncorrected.
- Readable answers are 4 to 45 per cent of trials, so every rate above is a small sample.
- On the rod task the model writes 1.000 (no contraction) in 45 to 60 per cent of its readable answers. Feedback does not move it off that value.

No arm produces a jump that replicates across both platforms.

Results: [results/ether_fp32_sophia.json](results/ether_fp32_sophia.json) and [results/ether_bf16_mps_a.json](results/ether_bf16_mps_a.json), [results/ether_bf16_mps_b.json](results/ether_bf16_mps_b.json) (the bf16 run was split across two files after a disk fill).

## Round five: the model writes the search (2026-12-17)

Same laws and instances as round four, but each attempt is a Python program that runs for 60 seconds, and the checker scores what it prints ([prog.py](prog.py)). Inkling on ALCF, 225 runs per arm.

| Run | Arm | Gaps found | Reached the true maximum |
|---|---|---|---|
| First | Sober | 56 | 9 |
| First | Doubt | 98 | 29 |
| Rerun | Sober | 42 | 6 |
| Rerun | Doubt | 103 | 23 |
| | Greedy search, no model | 128 | 42 |

- **Doubt beats sober, counted by instance.** Doubt has the higher gap rate on 10 of 15 instances in the first run and 11 of 15 in the rerun, and the lower rate on none. Instance-level p = 0.001 and 0.0005.
- **A program finds more than a model writing sets.** Against round four's hand-written sets, sober went from 0 gaps to 56 and 42, doubt from 24 and 21 to 98 and 103.
- **A plain greedy search beats both.** The model's best programs are worse than random restarts with the same time limit.

**Open sizes.** On 24 progression-free sizes past the proven range (n = 214 to 25,957, records from Wroblewski's table), no program passed a record in 144 runs per arm ([prog_b.py](prog_b.py)). Both arms tie the record at n = 364 and 382 and nowhere else. The model's laws are the sizes of the ternary constructions it knows (63, 127, 255, 511), and its programs stop one or two numbers past them.

**A skill that tells the model to break its law.** [skills/break-the-law](skills/break-the-law/SKILL.md) as the system prompt, against no system prompt, on 20 records held today: Schur and weak Schur numbers, superpermutations, difference sets, sorting networks, constant-weight codes, progression-free sets and circulant weighing matrices ([skill20.py](skill20.py), [check20.py](check20.py)). Neither arm passed a record.

**Haiku 5.5.** On sizes 30 to 56, Haiku's stated law equals the proven maximum on every Sidon size and sits at or above it on every progression-free size except n = 54 and 56. On the first of those (progression-free, n = 54, law 16, truth 18), sober and doubt each found 0 gaps in 24 runs ([haiku/](haiku/)).

One record did fall, but not to the loop: a search written by Claude in a session settled an open circulant weighing matrix, CW(504, 144) ([data/cw.jsonl](data/cw.jsonl), [plan.md](plan.md)).

## Reproduce

```
python sim.py     # checks the simulator against the 1903 Flyer
qsub run.pbs      # all arms; needs sft/ (the model) and base/nanochat/ (its code)
python check.py   # checks the set checker against the published optima
qsub gap.pbs      # round two, Qwen3.8-27B, all arms
python gap_api.py --model muse-spark-bf16 --effort low   # round two, ALCF-hosted models
python ether.py --runs 30 --trials 8   # Einstein test; on a Mac change device='cuda' to device='mps'
python gap_aws.py  # round three, Kimi K3.1 on Bedrock; stops at --budget dollars
python gap_aws.py --alcf --model inkling-bf16 --runs 15   # round four, ALCF-hosted
```

Every design and every answer: [results/flight.json](results/flight.json). Every set: `results/gap*.json`. An earlier, off-scope experiment (a fine-tune that taught the model to say "false") is in git history at `755d279`.
