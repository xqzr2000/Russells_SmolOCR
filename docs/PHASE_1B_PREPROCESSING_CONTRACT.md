# Phase 1B PR 6B — CPU preprocessing and sequence contract

**Decision record and implementation handoff, December 25, 2026.** Following the merged [PR #31 CPU component check](../results/phase1b-parity/README.md), Russell and ChatGPT agreed to the four directions below. This document is a **planning/review PR**, not evidence that these changes have been implemented. Codex implements and tests them in a **subsequent separate PR** only after Russell reviews this plan. The existing [23 Phase 1B decisions](PHASE_1B_RESEARCH_PLAN.md) remain in force.

[Current handoff](../agent-handoff/HANDOFF.md) · [Earlier CPU findings](../results/phase1b-parity/README.md) · [CPU diagnostic](../results/phase1b-parity/diagnostic.json) · [Standing rules](../AGENTS.md)

## Why now

The pinned CPU test found that nanoVLM's forced maximum-size policy enlarged a 512 × 512 image to 2,048 × 2,048, creating **17 tiles**. Our intended **2×2 merge** needs 256 image placeholders plus one tag per tile: 17 × 257 = **4,369 positions**, exceeding the configured 4,096-token context even before the prompt. The pinned SigLIP2 processor normalized to roughly [−1, 1], but nanoVLM's custom tiled path produced [0, 1]. The SmolLM2 tokenizer joined some prompt/answer strings differently from independently tokenized segments. PR #31 checked components and an upstream collator with fictional data; **no production VLM forward/loss path or pretrained visual embeddings were validated**.

Before preparing actual training examples, we need one deterministic and auditable *proposed* input contract.

## Four approved design directions

### A — Resize and image geometry

- **No forced enlargement to 2,048**. The 2,048 value is a **ceiling, not a target**. In particular, don't turn a 512-square input into 16 local tiles merely because max side is 2,048.
- **Preserve aspect ratio of original image content.** The current nanoVLM non-forced resizing can grow a 513×512 input to 1024×1024 after rounding both dimensions. Do **not** silently inherit that enlargement. Prefer a well-defined **pad-to-tile** strategy for incomplete tiles, while recording the original content dimensions, location and padding. Make interpolation and pad color explicit. Apply any *downscaling* only when a recorded dimension or tile/context cap requires it. Never stretch an image to a square.
- **Configurable per-task tile limits**, not one permanent task-agnostic threshold. Implement a hard cap and deterministic selection/rejection behavior, with no hidden removal of tiles or OCR labels. An initial **four local tiles plus a global overview** is a candidate test baseline for longer material (consistent with the existing Stage 2 config's suggested first lever), **not an approved data-quality cutoff**. Compare representative fictional text/table/formula dimensions, portrait pages, long thin lines and pathological images, and record potential legibility loss. A full-resolution local image that fits in one tile serves as its own global tile.
- Count actual emitted global/local tiles and image tags **after** the selected transform, and reject/queue any sample that would exceed the complete sequence budget. Record task, original/resized/padded geometry, grid, tile cap, interpolation, scale factor, overview placement/order, policy version and hashes. A rejected sample still counts as an attempted sample in a future approved pilot.
- Keep **2×2 patch merge / 256 visual positions per 512-pixel tile** as the *provisional* SmolOCR connector choice. Upstream nanoVLM's 4×4/64 is the separate comparison control; neither has a demonstrated OCR-accuracy advantage. Confirm encoder and connector dimensions and ordering without pretending synthetic tensors measure learned features.

### B — SigLIP2-compatible pixel normalization

- Treat the pinned `google/siglip2-so400m-patch16-512` processor configuration as the **reference** for RGB channel order, input scaling, per-channel mean/std and interpolation. In PR #31, its separate test applied **rescale 1/255, then normalize by mean 0.5 and std 0.5**; the custom nanoVLM tile path did not apply that normalization.
- Produce local tiles and any global overview using an explicitly versioned image transformation, then apply the same pinned SigLIP2 normalization to **every** emitted tile, including padded pixels. Avoid double normalization or a mix of [0, 1] and [−1, 1]. Retain enough intermediate hashes to audit the geometric transform independently from the final float tensor.
- Use the pinned SigLIP2 resize/interpolation policy as the initial reference (bilinear in the PR #31 check), while documenting any necessary departure for aspect-preserving tiling/overview. Test both rectangular and square images, all-black/all-white/half-intensity pixels, RGB channel identity, edge padding, extrema, and deterministic tensor outputs. Record differences relative to nanoVLM's bicubic resize and bilinear global overview; do not claim image quality equivalence.
- No pretrained vision weights are necessary for these CPU normalization tests; actual encoder feature parity remains **unverified** until separately approved.

### C — Explicit training sequence and loss masks

Use **base** SmolLM2-1.7B (no instruct/chat template) with the previously verified **66 registered atomic image/grid markers** and an explicit segment boundary. Proposed contract:

```text
BOS | image-marker IDs and placeholders | token_ids("OCR:\n") | token_ids(answer) | EOS
                                         prompt + separator   supervised target
```

`"Table:\n"` and `"Formula:\n"` replace `"OCR:\n"` by task. Here the **separator is a literal newline**, not a newly invented special token; `\n` is the visible spelling of one newline character. Encode **prompt plus separator as a single prefix segment**, encode answer as a **separate segment**, and concatenate **token IDs**, not text strings. Freeze the exact bytes of these three prefix variants in configuration and a versioned contract. Do not assume that tokenizing `prompt + separator + answer` as one string preserves the same boundary; the earlier join probes showed otherwise.

- Exactly one explicitly inserted BOS and EOS; do not rely on automatic chat-template or implicit `add_special_tokens` behavior. **BOS/EOS/UNK share ID 0** in the pinned base tokenizer, so distinguish them by position and purpose and never interpret raw ID 0 alone as a boundary. PAD may reuse EOS but is excluded from attention and labels where padded.
- Only the **answer IDs and one trailing EOS** contribute to language-model loss. All BOS/image-marker/image-placeholder/prompt/separator and padding positions receive label `-100`. Image placeholders must align exactly with projected image-vector count. Reject reserved markers inside raw labels.
- Verify **causal loss shifting** end to end in the actual *new training input/loss implementation* with a small CPU deterministic fixture or tiny test decoder: the first answer token must be predicted from the preceding prefix position; each subsequent target must be predicted from the immediately previous position. The previously tested collator's masks **do not prove** the shift is correct. Test answer length 0 rejection, exactly 4,096 acceptance, 4,097 rejection, reserved markers, prompt/answer token-boundary merging, padding and left/right placement, and equality of generated/recorded counts.
- Never silently truncate labels or rescale beyond the documented policy to make the example pass. Preserve original target and reason in an auditable rejected/pending diagnostic record. Existing earlier simulated byte-based results must remain unchanged.

### D — Preserve connector for the initial experiment

Retain `src/smolocr/model/connector.py`'s intended **2×2 merge and two-layer MLP** as the planned design, with the shared 4,096-context limit. Record that upstream's 4×4 / one-layer projector is **a comparison, not the final SmolOCR choice**. No GPU training, full-weight download or architecture performance claim is implied. Do not casually change `configs/model.yaml` to 4×4 just to make overflowing cases fit; if 2×2 cannot satisfy an example's budget, record the trade-off and revisit in an explicitly reviewed experiment.

## Codex's next implementation/results PR

After Russell merges this **planning PR**, Codex should start at the **then-current merged main**, check uncommitted work and open PRs, and produce a **separate implementation PR** with:

1. An importable, separately testable **CPU image preprocessing module** (geometry/tiling, overview, normalization and deterministic metadata); a separately testable **token/sequence assembly module** with stable masks and context accounting. Place reusable code under `src/smolocr/`; keep notebook and future Modal entrypoints thin. Preserve the prior parity diagnostic and simulation as immutable evidence.
2. Explicit versioned defaults/knobs in config: maximum side **ceiling**, optional per-task local tile cap, no forced max enlargement, aspect-preserving resizing/tiling/padding, normalization and exact `prompt + separator` bytes, special-token handling, the existing 2×2 projector. State any practical numerical starting caps as **provisional fixture policies** rather than measured training-data distributions. Avoid changing Stage 1/2 training budgets, sample quotas or training rights.
3. Deterministic tests around 511/512/513 dimensions, all three tasks, long/extreme aspect ratios, RGB values, pad/overview order, tokenizer joins, reserved tags, overlong output, image-vector count versus placeholder count, BOS/EOS/PAD semantics and causal loss shift. Use existing permitted fictional fixtures. Include one regression test that would fail under the old forced-enlargement or [0, 1]-only policy.
4. Evidence report and reproducibility instructions showing what was **observed on CPU**, what is **inferred from pinned source/config**, and what remains **unverified without pretrained weights**. Compare the new contract to PR #31 measurements; do not rewrite the original report to imply it was an incorrect execution. Run the **full locked pytest suite and Ruff** if the approved environment is available; if dependency availability blocks this, report the exact failures rather than declaring success.
5. In that implementation PR, update `results/README.md` with the findings, `notebooks/README.md` with a reader-friendly worked example, `docs/learning-log.md` and `agent-handoff/HANDOFF.md` with completion evidence and next blockers. Preserve Russell's **root README narrative**; make only a narrowly scoped verified progress edit if needed. Leave the PR unmerged for Russell.

## Authorization, blockers and exit gate

- **CPU-only, locally authored fictional images and text.** Existing pinned cache artifacts may be **reused offline** after SHA verification. **No new network downloads are authorized by this planning PR** (the earlier 6A download cap was for that completed milestone, not a reusable allowance). If a necessary dependency/asset is missing, stop and request a separate, explicit authorization with a size cap. Local CPU tests permitted by `AGENTS.md` remain allowed.
- **No real datasets, OmniDocBench pages, source retrieval, WSL2/Drive transfer, Colab execution, model weight downloads, GPU/H100/Modal allocation, training or real-data pilot.** Source rights and full benchmark exclusion remain blocked, as does Phase 1B PR 6.
- Done means the image transform, positional accounting, tokenizer segments and masking/shift behavior are **implemented and tested** in an independently reviewable CPU path, with results explicitly separated from remaining pretrained/integrated-model uncertainties. Do not mark source or training readiness cleared.
- **After** the implementation PR is reviewed and merged, Russell and ChatGPT may choose **one narrowly bounded real source** for a permissions/format review; that is a separate decision and does not automatically authorize downloading data.

## Ownership

Russell approves direction, source/compute boundaries and merges. ChatGPT works with Russell on the plan and reviews findings after merge. Codex implements/tests and writes the evidence and educational updates. The Gemini-powered Colab agent is not needed for this CPU milestone. Follow [Who We Are](../agent-handoff/README.md) and [writing conventions](WRITING_CONVENTIONS.md).
