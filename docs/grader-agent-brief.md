# Brief: the PRD and Spec of the grader agent (s81)

**Date:** 2026-12-14. **Parent:** `docs/decisions.md`, entry "the grader agent is the first loop agent (s81)".

Clause names, file paths, keys and code spans are technical names.

## Purpose

The operator ruled that the evaluation of the STE adapter becomes the first loop agent.
The evaluation runs the held-out lists through the model, checks and grades the outputs, and reports how well each adapter does.
WeaverTrain does not build that loop. WeaverTrain writes its PRD and its Spec.
The platform team builds the loop from them.

WeaverTrain keeps the training. It trains the adapters, exports them, seals them and hands them over.

## What this stack contains

1. This brief and the decisions entry.
2. `docs/grader-agent-PRD.md`: the problem, the users, the goals, the non-goals and the flows.
3. `docs/grader-agent-Spec.md`: numbered `GRADER-*` clauses for the handover, the state, the loop steps, the model calls, the review, the bars and the report.

This stack is documents only. It adds no code, no data and no run.

## Inputs to the documents

- The s81 plan as the operator ruled it on 2026-12-13 and 2026-12-14:
  - forward first, with the Granite R1 regime and the frozen 200-pair build;
  - the forward bar;
  - reverse pairs from accepted forward outputs;
  - one adapter for both directions;
  - the round trip as a diagnostic only;
  - a full hand review with Correct or Incorrect and a note per answer;
  - the review in a page that keeps the model's grade hidden until the person grades.
- The platform pieces as the Planner described them on 2026-12-14:
  - an appliance with one base model;
  - a model server that loads adapters and selects one per request;
  - a SQLite state store with a declared schema and named read-only queries;
  - Install state;
  - one Python loop program;
  - Weaver Web for people.

  WeaverTrain cannot read the other repositories. The Spec marks each need that this description does not cover as an open item.

## The approved design (2026-12-14)

After the first draft, the operator approved the agent design: an agent is a model, one fixed loop, and a database the operator manages. The agent works inside in STE.
The grader is the first job the agent runs on itself: the fixed loop over a sample table with columns A to E, one pass per column, with the context cleared between passes, then a grade per row.
The PRD and Spec follow that design. The checks, the frozen sets, the 400-segment reverse source and the bars carry over from the first draft.

## Limits

- No ASD-STE100 text goes into these documents. The word list and the forward prompt come from the standard, so the documents name them only by hash.
- No host names, addresses or accounts.
- No text from the operator's own conversations. The Spec names that sample set as an input the operator supplies.
- No string-overlap score is a bar anywhere.
