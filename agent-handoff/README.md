# How we collaborate on SmolOCR

[Project README](../README.md) · [Current handoff](HANDOFF.md) · [Phase 0–2 plan](../docs/PHASE_0_2_PREPARATION_PLAN.md) · [Learning log](../docs/learning-log.md)

## Who We Are

We are Russell working with a team of agents. The agents write most of the code, so this project is not a showcase of my coding. It shows how we put computing power to work that was out of my reach before. I choose the question, the machines and the budget, and I answer for the result.

**December 25, 2026.** Russell ran the [Phase 0B external baselines](../results/phase0b/README.md) on a Colab L4 and the [Phase 1A fixture replay](../results/phase1a/README.md) on Colab CPU. Codex checked the scores, reproduced both fixture environments on CPU, and implemented the Step 1 CPU model connection; Antigravity fixed two test-only issues and verified all nine random-weight CPU connection checks, full `pytest`, and Ruff in [PR #38](https://github.com/xqzr2000/Russells_SmolOCR/pull/38). SmolOCR training has yet to begin. Modal spend is USD 0.

| Contributor | Responsibility in this project | Boundary |
| --- | --- | --- |
| **Russell** | Learner, project owner and final editorial decision-maker. Defines the questions, approves changes and GPU spending, operates Colab, reviews the evidence and merges PRs | Does not claim to write every line of agent-produced code or prose |
| **ChatGPT** | Researcher and planner with Russell. Periodically reviews the lessons after merge and edits the guides and plans as needed | Does not run Colab/Modal experiments or substitute plans for measured results |
| **Codex** | Implements, tests, verifies and writes technical reports, implementation notes and the learning log. Built the [evaluator](https://github.com/xqzr2000/Russells_SmolOCR/pull/12), [CPU pipeline](https://github.com/xqzr2000/Russells_SmolOCR/pull/18) and Step 1 connection path, and replayed the four saved model reports | Does not treat an offline test as a GPU reproduction; asks Russell before editing `results/` or `notebooks/` subfolder READMEs |
| **Antigravity** (Google's coding agent) | Separate from the Colab agent. Covers Codex-style implementation, debugging, CPU/Colab-adjacent verification, evidence prep and PR/handoff updates directly via GitHub. Fixed the Step 1 test fixture/lint issues and completed the random-weight CPU verification in [PR #38](https://github.com/xqzr2000/Russells_SmolOCR/pull/38) | Does not treat random-weight CPU checks as GPU or pretrained reproductions; asks Russell before editing `results/` or `notebooks/` subfolder READMEs; approves no downloads, spending or merges |
| **Claude** | Reviews all the work once in a while and reports findings to Russell. Set up the repository from December 5: the first README, plan documents, Python skeleton, configs, Modal app stubs and companion notebook. Later added the OCR survey, the verification plan and the notes on how a VLM reads an image | Has not run any experiment here. Leaves fixes to Codex/Antigravity and milestone plans to ChatGPT |
| **Colab agent (powered by Gemini)** | Supplied the handoff behind the Phase 0–2 plan. Prepared the Phase 0B notebooks and assisted Russell with troubleshooting | Does not independently sign off on its own run's evidence |

Work marked "planned" is a role assignment, **not a claim that it has already happened**. The Phase 0–2 collaboration plan was discussed with Russell and drafted by ChatGPT. A later record should name who actually performed each milestone.

### What we decided, and what went wrong

| Decision | What went wrong | What we did |
| --- | --- | --- |
| Post-train an existing model instead of pretraining a 1B model from scratch | Modal's H100 price was USD 4.29 an hour, not the USD 3.95 in the first plan | Re-costed the plan and raised the budget from USD 300 to USD 350 ([training cost](../docs/training-cost.md)) |
| Score every model on the same 50 crops | The dataset's default version had moved on, and two English table references failed parsing | Codex pinned the v1.5 release, left out the two broken tables and fixed the 50 crop IDs before any model ran ([Phase 0A](../docs/PHASE_0A_EVALUATION.md)) |

### The computing power we use

| Platform | What we use it for | So far |
| --- | --- | --- |
| **GitHub Codespaces** | The control room: code, tests and cloud commands, with no GPU | Devcontainer set up |
| **Google Colab** | Baselines and small pilots with Russell's approval | CPU crop check, two L4 passes and the CPU fixture replay. A100 validation remains open |
| **Modal** | The full training on H100s, up to USD 350 | Locked. Nothing run, USD 0 spent |

The [devcontainer](../.devcontainer/devcontainer.json) describes the whole workspace in one file, so every new Codespace starts with the same setup on any computer with a browser. We write and test there without a GPU, and rent one only when the code is ready. Keys live in Codespaces secrets, not in the repo.

### Reading the commit history

A GitHub commit may appear under Russell's account even when an agent drafted or reviewed the change. GitHub authorship alone does not settle the division of work. Keep meaningful contribution and review records beside the results.

## Voice and credit

Use **`I`** for Russell's personal goals, actions and reflections when he supplied or has adopted those words. Use **`we`** for actual collaborative work. Use neutral factual or named-agent prose for technical reports, handoffs and provenance. Do not switch arbitrarily between `I` and `Russell` in a personal narrative. A result is only a result if evidence exists; predictions, estimates and planned work must be named as such.

Read the [detailed writing convention](../docs/WRITING_CONVENTIONS.md) before changing any major narrative or study guide.

## A work cycle

| Step | Who acts | Handed to the next person/agent |
| --- | --- | --- |
| **Plan** | Russell chooses priorities with ChatGPT; ChatGPT writes the milestone specification | Plan PR, gate checklist, estimated resources, handoff |
| **Approve** | Russell reviews and merges the plan | Immutable main commit SHA; explicit scope |
| **Implement** | Codex or Antigravity writes reusable code and tests in PRs | CPU test record, changed paths, documented missing checks |
| **Execute** | Russell and the Gemini-powered Colab agent (or Antigravity on CPU/GitHub workflows) use the merged SHA | Executed notebook or verified branch, timestamped small artifacts, observed hardware, logs and failures |
| **Verify and write** | Codex or Antigravity independently checks evidence, asks Russell questions before updating `results/` or `notebooks/` subfolder READMEs, and updates the learning log and handoff | Verified evidence, learning log, handoff, and Russell-aligned [results](../results/README.md) / [worked examples](../notebooks/README.md) |
| **Review and merge** | Russell reviews the evidence and writing, decides what to accept and merges the PR | Updated `main` becomes the next source of truth |
| **Reflect and plan** | After several related merges or a completed phase, Russell and ChatGPT discuss progress, lessons, open questions and next steps | ChatGPT revises the educational material and research plan as needed. This periodic review happens after merge. |
| **Periodic review** | When Russell asks, Claude [reviews all the work](reviews/README.md) on current `main` | A dated findings file and an updated handoff, for ChatGPT and Russell to plan from and Codex or Antigravity to fix. Routine PRs do not wait for it. |

Not every step needs a GPU. A model download or A100 session requires Russell's separate approval; merging a plan alone is not runtime permission. An H100 run requires an additional explicit decision after the readiness gates.

## Corrections and evidence

Keep one **original executed notebook** and, if changed, a clearly named **reviewed/corrected edition** with an explanation of every material adjustment. Include model IDs/revisions, exact source commit, dataset/crop manifest hash, commands, environment, output logs, failures, and whether a claim is measured or estimated. Do not silently edit the original output to make a run appear to pass.

To start a session, Russell tells an agent **"Continue SmolOCR"**. The agent reads [`AGENTS.md`](../AGENTS.md) and the [turn table](HANDOFF.md#whose-turn-is-it), then verifies live `main` and open PRs. [Work passes through the repo](../AGENTS.md#pass-work-through-the-repo-not-through-russell), so Russell does not carry text between agents. After a substantive change, update `HANDOFF.md` and [the learning log](../docs/learning-log.md) in the same PR as relevant.

The Qwen4 repository is a [reference case study](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/tree/main/agent-handoff), not evidence that SmolOCR has completed any corresponding runs.
