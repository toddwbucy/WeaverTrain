# Brief: the forward bar reads its interval (GRADER-BAR-FORWARD part 2)

**Date:** 2026-12-16. **Parent:** [`docs/grader-agent-Spec.md`](grader-agent-Spec.md), section 9, GRADER-BAR-FORWARD item 2 and GRADER-INTERVAL.

Clause names, file paths, keys and code spans are technical names.

## Purpose

Spec section 9 words part 2 of the forward bar on counts: the new adapter's Incorrect count is "no higher than" the old adapter's.
GRADER-INTERVAL then says "No rise" means "no rise these counts can show".
The grader applied the raw counts.

On the s96 forward stage the pick had 4 counted Incorrect of 64 and the old adapter 3 of 61.
The difference in rates, new minus old, has a 95% interval of -8.0 to +10.7 points.
The raw counts fail the bar, but the counts cannot show a rise.
The operator ruled on 2026-12-16 at 13:42 UTC that part 2 is read through the interval.

## Clauses

**GI-PART2.** Part 2 of the forward bar passes when the lower bound of the 95% interval of the difference in Incorrect rates (Newcombe, new minus old, as already reported) is at or below zero.
- The count comparison stays in the record as `count_pass`. It is reported and is never a bar.
- The record names the reading applied: `"reading": "interval"`.
- With no interval (an arm with no items), part 2 does not pass.

**GI-SCOPE.** The ruling covers the forward bar only, at both of its uses: the picked forward epoch and the picked stage-two epoch.
- GRADER-BAR-REVERSE is not changed. Its part 2 ("no more errors") still compares the shares, and its part 3 (the 10% floor) is unchanged.
- Part 1 of the forward bar (the accepted count against the old count minus the margin) is unchanged.

**GI-SPEC.** Spec section 9 item 2 gains one sentence that cites the ruling.

## Order

1. This brief.
2. The code, `scripts/grader/grader_report.py`, with tests: 4 of 64 against 3 of 61 passes, and a rise whose interval lies wholly above zero fails.
3. The Spec sentence.
