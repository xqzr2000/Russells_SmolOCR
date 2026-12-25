# Writing and Authorship Convention

Adapted from the [Qwen4 collaboration case study](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/main/docs/WRITING_CONVENTIONS.md) for SmolOCR. See [Who We Are](../agent-handoff/README.md#who-we-are).

## Who writes and who decides

Russell makes final editorial decisions and reviews and merges each PR. Codex drafts and maintains the technical writing while implementing and checking the work. ChatGPT leads research and planning with Russell and periodically edits the educational writing after merge.

| Document | Primary responsibility | What belongs here |
| --- | --- | --- |
| [Main README](../README.md) | Russell owns the narrative | Update verified progress only. Preserve the personal voice, motivation, structure and layout unless Russell explicitly requests a change. |
| [Results](../results/README.md) and phase reports | Codex | What changed, how we checked it, measured outcomes, limitations and links to original evidence |
| [Notebook guide](../notebooks/README.md) | Codex | How the system works, what went wrong, a worked example and links to the code |
| Implementation notes and [learning log](learning-log.md) | Codex | How to reproduce the work, decisions, mistakes and lessons |
| Research plans and roadmap | Russell and ChatGPT | Questions, design, controls, resources and acceptance criteria. Codex checks feasibility. |
| [Current handoff](../agent-handoff/HANDOFF.md) | Agent completing the milestone | Verified state, open questions and proposed next steps. The incoming agent checks live main and PRs. |

## Writing for learners and future employers

Assume basic programming knowledge and little machine learning experience. Give a reader who has a minute the question, finding, decision and evidence. Give a reader who stays a way to repeat the reasoning. Show Russell's learning through choices he made and evidence he weighed. Avoid guessing what he felt, claiming he wrote agent-produced code or assigning a decision to him without a record.

When a milestone yields a meaningful finding, Codex updates both educational READMEs in the same PR. Use these seven elements where they help the reader. Let the discovery determine the order and depth.

1. **Intuition.** Start from a concrete problem and define unfamiliar terms when they first matter.
2. **Worked example.** Show the inputs, units, arithmetic and interpretation. Label hypothetical numbers.
3. **Visual explanation.** Use a diagram, illustration or animation when it clarifies a relationship. Include a text explanation, readable labels and a source for plotted data.
4. **Implementation.** Link the concept to a function, configuration or test. Check runnable examples before publishing.
5. **Debugging.** Preserve the original observation. Explain the competing explanations, the check that distinguished them and any remaining failures.
6. **Engineering judgment.** Explain which options were available, the cost or risk of each and why a particular choice made sense.
7. **Research direction.** Connect the finding to the project's question and identify the measurement that could change the next decision.

For example, the [Phase 0B results](../results/phase0b/README.md) report how many saved tables became scorable after wrapper removal. The [guide](../notebooks/README.md#4-the-failure-that-taught-us-the-most) lets a reader inspect a wrapper and see why a parser stopped. Keep the detailed record in one place and link to it from both pages.

## After merge

After several related PRs or at a phase boundary, Russell and ChatGPT discuss what changed, what Russell learned, which uncertainties remain and what to investigate next. ChatGPT revises the explanations and research plan as needed through the normal PR process. Routine implementation PRs do not wait for this editorial discussion. Experiment approvals and evidence checks still apply.

## Narrative voice and credit

| Context | Perspective | Example |
| --- | --- | --- |
| Russell's motivation, choices, learning and adopted observations | **I / my** | “I wanted to learn how image patches enter a language model.” |
| Joint design, experiments, review and documentation | **We / our** | “We designed a fixed crop manifest before benchmarking.” |
| Specific agent action or verification | **Name the agent** | “Codex reproduced the TEDS calculation on CPU.” |
| Formal evidence, audit logs and handoffs | **Neutral or named provenance** | “Russell authorized the A100 session; the Colab agent built the export.” |
| Generic scientific explanation | **Neutral** | “The connector projects visual features into the decoder width.” |

**These examples illustrate wording only. Verify each action before attributing it.**

- `I` describes Russell's actual personal experience or words he reviews and adopts. Agents must not fabricate reflections.
- Introduce the team as **“Russell working with a team of agents”**, or name the agent. Do not write “me and AI”, “Russell and AI” or “AI collaborators”: the agents are teammates with clear responsibilities, not a tool.
- `We` means meaningful collaboration, **not** equal authorship or that each agent executed the same experiment. Attribute significant contributions.
- In personal reader-facing prose, keep the narrator consistent. Avoid an unexplained mix of first-person `I` and third-person `Russell`. Evidence logs may name Russell, with dates and operators, for audit clarity.
- Differentiate **proposal, prediction, estimate, dry-run, CPU test, Colab measurement, H100 measurement, independently checked result**. Do not imply GPU experiments were run just because configuration files exist.
- Keep generated notebooks' original code/output and the first export intact. Link any corrected editions and their review. Never rewrite historical plans to pretend they were always current.
- Use clear source paths, commit SHA, model/dataset revision, environment, units, counts, and failure details. Cite empirical claims next to the evidence.
- Explain engineering reasoning to future learners and recruiters, not just the eventual result. Teach why an implementation decision was made and what evidence could disprove it.
- Use natural prose rather than making project documents sound like an agent narrating Russell's actions from afar.
