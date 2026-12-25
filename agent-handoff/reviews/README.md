# Claude's periodic reviews

[Current handoff](../HANDOFF.md) · [How we collaborate](../README.md#a-work-cycle) · [Standing rules](../../AGENTS.md)

Claude reviews all the work once in a while, when Russell asks. Good moments are the end of a phase and the step before we first use a GPU for something new. Routine PRs do not wait for a review.

| Date | Commit reviewed | Question | Outcome |
| --- | --- | --- | --- |
| [December 25, 2026](2026-12-25-before-connecting-the-model.md) | [1144cb0](https://github.com/xqzr2000/Russells_SmolOCR/commit/1144cb0) | Are we ready to connect SigLIP2, the adapter and SmolLM2? | Yes on CPU. Four fixes come before any L4 session |

## How to run one

1. Russell asks for a review and names the next step if there is one. Claude records the exact `main` commit and the open PRs.
2. Read the code, tests, configurations, plans and saved evidence. Run the full locked suite, Ruff and the checksum lists on CPU. Test suspicions with small throwaway checks. Use no GPU, model download, dataset or paid compute.
3. Recheck every open finding from the last review.
4. Add one dated file here. Put what blocks the next step first, then what needs a decision, then what can wait. For each finding give the evidence and say whether it was tested, calculated or read from the code.
5. Update the table above and the next step in [HANDOFF.md](../HANDOFF.md) in the same PR. Russell reviews and merges it.
6. ChatGPT turns accepted findings into a milestone plan with Russell. Codex fixes them and records the fixing PR beside each finding.

A review does not approve spending, downloads, a plan or a merge.
