# Writing and Authorship Convention

Adapted from the [Qwen4 collaboration case study](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/main/docs/WRITING_CONVENTIONS.md) for SmolOCR. See [Who We Are](../agent-handoff/README.md#who-we-are).

## One narrator; transparent collaboration

| Context | Perspective | Example |
| --- | --- | --- |
| Russell's motivation, choices, learning and adopted observations | **I / my** | “I wanted to learn how image patches enter a language model.” |
| Joint design, experiments, review and documentation | **We / our** | “We designed a fixed crop manifest before benchmarking.” |
| Specific agent action or verification | **Name the agent** | “Codex reproduced the TEDS calculation on CPU.” |
| Formal evidence, audit logs and handoffs | **Neutral or named provenance** | “Russell authorized the A100 session; the Colab agent built the export.” |
| Generic scientific explanation | **Neutral** | “The connector projects visual features into the decoder width.” |

**Do not claim the example actions above occurred; they illustrate intended phrasing only.**

- `I` describes Russell's actual personal experience or words he reviews and adopts. Agents must not fabricate reflections.
- Introduce the team as **“Russell working with a team of agents”**, or name the agent. Do not write “me and AI”, “Russell and AI” or “AI collaborators”: the agents are teammates with clear responsibilities, not a tool.
- `We` means meaningful collaboration, **not** equal authorship or that each agent executed the same experiment. Attribute significant contributions.
- In personal reader-facing prose, keep the narrator consistent. Avoid an unexplained mix of first-person `I` and third-person `Russell`. Evidence logs may name Russell, with dates and operators, for audit clarity.
- Differentiate **proposal, prediction, estimate, dry-run, CPU test, Colab measurement, H100 measurement, independently checked result**. Do not imply GPU experiments were run just because configuration files exist.
- Keep generated notebooks' original code/output and the first export intact. Link any corrected editions and their review. Never rewrite historical plans to pretend they were always current.
- Use clear source paths, commit SHA, model/dataset revision, environment, units, counts, and failure details. Cite empirical claims next to the evidence.
- Explain engineering reasoning to future learners and recruiters, not just the eventual result. Teach why an implementation decision was made and what evidence could disprove it.
- Use natural prose rather than making project documents sound like an agent narrating Russell's actions from afar.
