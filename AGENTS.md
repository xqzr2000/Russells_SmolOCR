# Working in Russells_SmolOCR

Start with [the Phase 1B research plan](docs/PHASE_1B_RESEARCH_PLAN.md) and [the current handoff](agent-handoff/HANDOFF.md) (complete next-agent assignment), [how we collaborate](agent-handoff/README.md), [CPU pipeline](docs/phase1a-example/README.md), [Colab replay review](results/phase1a/README.md), [Phase 1A implementation contract](docs/PHASE_1A_DATA_ENGINEERING.md), and [the approved Phase 0–2 preparation plan](docs/PHASE_0_2_PREPARATION_PLAN.md). Check live `main`, the working branch, and open PRs before using a handoff's recorded SHA. Do not overwrite uncommitted work.

## Authority and roles

- **Russell** chooses project goals, runs/authorizes Colab, approves compute and downloads, makes final editorial decisions, reviews and merges every PR, and decides whether to advance. Do not infer approval from a proposal, a notebook cell, or an existing Modal configuration.
- **ChatGPT** leads research and planning with Russell. After related PRs merge or a phase concludes, review the findings and lessons together. Edit the educational writing and update future plans as needed. Do not claim to have operated Colab or Modal.
- **Codex** implements and tests the Python harness, fixes code under review, checks executed evidence against the merged plan, and opens code/results PRs. Codex writes implementation notes, results reports and the learning log. Distinguish its independent CPU checks from GPU reruns.
- **Antigravity** (Google's coding agent, separate from the Colab agent) covers Codex-style implementation, debugging, CPU/Colab-adjacent testing, evidence verification, and branch/PR/handoff updates directly via GitHub. Does not treat random-weight CPU checks as GPU or pretrained reproductions, and never downloads unauthorized weights, spends GPU compute, pushes directly to `main`, or merges PRs without Russell's approval.
- **Claude** reviews all the work once in a while: code, tests, configurations, plans, documents and saved evidence on current `main`. Report findings to Russell, most important first, and separate what blocks the next milestone from what can wait. Leave fixes to Codex/Antigravity and milestone plans to ChatGPT. Save each review in [`agent-handoff/reviews/`](agent-handoff/reviews/README.md) and update the handoff in the same PR. This review is periodic, not a step in every PR, and it approves no spending, download or merge.
- **Colab agent (powered by Gemini)** prepares and troubleshoots Colab notebooks at an exact merged commit; Russell authorizes and operates the session. Preserve the original executed notebook, run outputs, deviations, and failures.

All changes go through PRs; **never push directly to `main` or merge without Russell's review**. A planning PR is not approval to run code with paid GPUs.

## Source of truth

1. The current `main` commit and merged, milestone-specific plans govern experiments.
2. This file holds standing rules; [`agent-handoff/HANDOFF.md`](agent-handoff/HANDOFF.md) is the **single mutable status/handoff**. Update it in the same PR when milestones change.
3. [`docs/learning-log.md`](docs/learning-log.md) is the dated learning record; [`docs/training-cost.md`](docs/training-cost.md) holds the budget, estimates and actuals; [`docs/handoff.md`](docs/handoff.md) is the **original historical handoff** and must not be silently rewritten.
4. **Root `README.md` is strictly progress-only.** Update verified progress/status only when it changes. Never change Russell's narrative, voice, structure, personal story or motivation, including the contrast between accessible open weights and scarce training compute. Any narrative or structural edit requires Russell's explicit request.

## Educational writing in milestone PRs

- **Protect Russell's narrative across agents:** Because multiple agents collaborate on this repo, **ask Russell questions first before updating `results/` or `notebooks/` subfolder READMEs** (`results/README.md`, `notebooks/README.md`, and phase/milestone subfolder READMEs) so Russell controls the narrative, framing and emphasis.
- When updating [results](results/README.md) and the [learning guide](notebooks/README.md) as work progresses, include clear **basic-knowledge explanations** so Russell (and readers) can build an accurate mental model, show what the evidence supports, and cross-link the evidence, implementation and tests. Do not add personal `I`/`my` reflections until Russell reads the update and discusses edits; fold any confusing points raised in discussion back into the guide for all readers.
- Write for readers with basic programming skills and limited ML experience. Help employers and recruiters see Russell's learning through real decisions, trade-offs and checks. Credit the actual operator, implementer and reviewer. Follow the [writing conventions](docs/WRITING_CONVENTIONS.md).
- Russell reviews and merges. Periodic editorial review with ChatGPT follows the merge. Routine PRs can proceed without waiting for that discussion. The agent completing a milestone updates the handoff with the evidence and the next unresolved question.

## Pass work through the repo, not through Russell

Russell should not have to copy text between agents. A session starts when Russell says **"Continue SmolOCR"**.

1. **Start.** Read this file and the [current assignment](agent-handoff/HANDOFF.md#next-discussion-with-chatgpt). Check live `main` and open PRs. If the turn table names you, do that work. If it names someone else, tell Russell whose turn it is and stop.
2. **Finish.** Put your output in the repo through a PR. In the same PR, update the turn table so the next agent can begin from the file alone. Do not end with a prompt for Russell to paste.
3. **Ask once.** Write questions for Russell in the PR description, each with a recommendation. When Russell answers, record the decision and date in the handoff's decision table.
4. **Approve.** Merging a plan approves its CPU work. Downloads, GPU sessions, spending, data sources and transfers still need Russell's explicit yes, recorded in that table. An agent never marks its own request as approved.
5. **Keep private things out.** The repo is public. Model answers on benchmark images, benchmark text and images, and personal details stay out. Share checksums and scores instead.

If you cannot open a PR, say so plainly and give Russell one file to commit.

## Plan → execute → independent review → merge

1. Russell and ChatGPT agree on a precise milestone: hypothesis, control, dataset, output schema, exit criteria, hard stop, costs, and risks. Codex or Antigravity checks/implements as assigned. Russell merges the plan PR before experiments.
2. For **CPU-only** work, Codex or Antigravity may run unit tests and small licensed fixtures for implementation review. Record exact commands, environment and failures; no benchmark claims from mock data.
3. For **Colab** work, Russell authorizes the resource and downloads separately. The Colab agent (or Antigravity when preparing/verifying Colab-adjacent work) checks out **the exact merged main commit SHA**, records it in the notebook/handoff, verifies hardware/compute-unit rate, and runs only the approved scope. No substitutions or silent retries.
4. Codex or Antigravity checks the exported notebook, original outputs, manifests and scripts against the approved plan; reruns offline checks where possible; asks Russell before editing `results/` or `notebooks/` subfolder READMEs; and files a results PR. Russell reviews and merges. Preserve the original export distinct from corrected/reviewed copies.
5. Only accepted evidence and a new plan can advance to the next phase. A handoff or notebook marked `ready` does not itself authorize spending.
6. Once in a while, Russell asks Claude to [review all the work](agent-handoff/reviews/README.md). Claude files the findings by PR. ChatGPT and Russell turn accepted findings into the next plan, and Codex or Antigravity fixes them.

## Compute, storage and safety

- **H100 is locked.** No Modal H100 allocation or full-training launch in Phases 0–2. A **separately approved** 15–20 minute H100 pricing/throughput probe is considered only after Phase 0 baseline, Phase 1 data, and Phase 2 Colab smoke evidence have been reviewed and accepted. Full Stage 2 requires a further budget decision.
- **CPU first** for Phase 1A/1B. **A100-40GB is preferred for approved Phase 2 training pilots**, but Colab allocation can be **L4 instead**. Record actual GPU and memory; on L4 proceed only with a smaller separately approved, memory-safe pilot (or remain CPU-only). Never silently substitute L4 measurements for A100/H100 or change batch/model/evaluation scope. A100-80GB requires memory evidence and separate approval. A100 timing cannot establish H100 dollars per million samples.
- GPU/download cells must be explicitly gated; on CPU/prep copies they default to `False`. GPU notebooks must end with a guarded `CONFIRM_UNASSIGN = False` cell that can call `runtime.unassign()` when Russell opts in. Stop/unassign and report status; do not assume release succeeded.
- **Storage policy for Phase 1 onward:** preprocess **on CPU and local ephemeral disk** (`/content` in Colab); Google Drive is an **optional durable cache of explicitly approved, license-cleared, versioned prepared-data shards** under a proposed `MyDrive/smolocr_data/phase1/` path. Keep small hashed logs in `MyDrive/smolocr_runs/`. Drive is **not** the training hot path: copy bundles to local disk and verify checksums before use. No bulk Drive uploads, new dataset downloads, or source changes without Russell's separate approval. Do not treat a future Modal H100 as having direct Drive access; stage to a separately approved training-accessible store and measure transfer costs. No unlicensed or unclear-rights images/targets, private tokens or secrets in Git/Drive.
- Do not invoke the currently H100-decorated `modal_apps/*.py` for a Colab or CPU smoke test. Extract reusable `src/smolocr/` implementations and keep Modal entrypoints thin, once the appropriate implementation PR merges.
- A trained checkpoint, an inference baseline, a CPU assertion and a cost estimate are four different kinds of evidence. Label them correctly.

## Before requesting Russell's next action

Link the merged SHA and all relevant PRs; state `done / blocked / unverified`, concrete evidence, reproducibility commands, costs actually incurred (or explicitly zero/unmeasured), the next proposed task, and **whether any GPU or download authorization is required**. Do not mark a phase complete while its gate remains untested.

Scope remains text blocks, tables and formulas on ground-truth crops. [The optional Phase 6 OCR verifier](docs/verification-plan.md) is a future proposal, not part of the current work.
