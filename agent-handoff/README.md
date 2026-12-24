# How we collaborate on SmolOCR

[Project README](../README.md) · [Current handoff](HANDOFF.md) · [Phase 0–2 plan](../docs/PHASE_0_2_PREPARATION_PLAN.md) · [Learning log](../docs/learning-log.md)

## Who We Are

We are Russell working with a team of agents. The agents write most of the code, so this project is not a showcase of my coding. It shows how we put computing power to work that was out of my reach before. I choose the question, the machines and the budget, and I answer for the result.

**December 24, 2026.** Russell ran the [Phase 0B external baselines](../results/phase0b/README.md) on a Colab L4. Codex independently verified the scores on CPU. SmolOCR training has yet to begin. Modal spend is USD 0.

| Contributor | Responsibility in this project | Boundary |
| --- | --- | --- |
| **Russell** | Human learner, project owner and final decision-maker. Defines the questions, approves changes and GPU spending, operates Colab, reviews the evidence and merges PRs | Does not claim to write every line of agent-produced code or prose |
| **ChatGPT** | Milestone planner, reviewer, educator and documentation drafter | Does not run Colab/Modal experiments or substitute plans for measured results |
| **Codex** | Built the Phase 0A CPU evaluator, its tests and the 50-crop manifest ([PR #12](https://github.com/xqzr2000/Russells_SmolOCR/pull/12)). Replayed all four Phase 0B reports and tested strict wrapper removal | Does not treat an offline test as a GPU reproduction |
| **Claude** | Set up the repository from December 5: the first README, plan documents, Python skeleton, configs, Modal app stubs and companion notebook. Later added the OCR survey, the verification plan and the notes on how a VLM reads an image | Has not run or reviewed any experiment here. No role is assigned for Phases 0–2 |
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
| **Google Colab** | Baselines and small pilots with Russell's approval | CPU crop check and two L4 passes. A100 validation remains open |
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
| **Implement** | Codex writes reusable code and tests in PRs | CPU test record, changed paths, documented missing checks |
| **Execute** | Russell and the Gemini-powered Colab agent use the merged SHA | Executed notebook, timestamped small artifacts, observed hardware, logs and failures |
| **Independently review** | Codex verifies evidence and feasible CPU calculations; ChatGPT synthesizes decisions | Results PR, corrections and limitations, updated handoff |
| **Accept** | Russell reviews and merges results and decides next milestone | Updated `main` becomes the next source of truth |

Not every step needs a GPU. A model download or A100 session requires Russell's separate approval; merging a plan alone is not runtime permission. An H100 run requires an additional explicit decision after the readiness gates.

## Corrections and evidence

Keep one **original executed notebook** and, if changed, a clearly named **reviewed/corrected edition** with an explanation of every material adjustment. Include model IDs/revisions, exact source commit, dataset/crop manifest hash, commands, environment, output logs, failures, and whether a claim is measured or estimated. Do not silently edit the original output to make a run appear to pass.

For a new session an agent should read [`AGENTS.md`](../AGENTS.md) and the [current handoff](HANDOFF.md), then verify live `main` and open PRs. After a substantive change, update `HANDOFF.md` and [the learning log](../docs/learning-log.md) in the same PR as relevant.

The Qwen4 repository is a [reference case study](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/tree/main/agent-handoff), not evidence that SmolOCR has completed any corresponding runs.
