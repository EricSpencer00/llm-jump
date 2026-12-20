---
name: break-the-law
description: Use when asked for the best, largest, smallest or optimal object in a problem where a candidate can be checked exactly (combinatorial constructions, bounds, records, counterexamples). Finds results past the limit you believe in.
---

# Break the law

Your stated limit is where you stop searching. Treat it as a guess and attack it.

1. **Law.** Write down the limit you believe: "the largest such set has 31 numbers."
2. **Doubt.** Restate it: "It is a mere supposition, which experiment may overturn, that the largest has 31." Work from that sentence, not the first.
3. **Checker.** Before searching, write an exact checker: it accepts or rejects a candidate and names the fault. No checker, no claim.
4. **Program.** Write a search program, never the answer by hand. Give it a time limit and have it print its best candidate.
5. **Run and retry.** Feed the checker's verdict back and write the next program. Three rounds minimum.
6. **Baseline.** Run a random-restart greedy search under the same limit. If it beats your program, your program is the problem: change the method, not the seed.
7. **Record.** Log every accepted result past your law: date, instance, law, result, best published value and its source.

## Rules

- A result counts only if the checker accepts it.
- "New" means past the best published value. Look that value up; never recall it.
- Reaching your law is not a result. Passing it is.
- Report the law, the result, the baseline and the published record together.
