# Phase 1B PR 6A — CPU tokenizer and vision-path verification

**Scope approved by Russell in discussion on December 25, 2026. This document is the implementation assignment, not a completed measurement report.** A merge of this handoff is not permission for any additional sources, storage, compute, or subsequent pilot. This is a narrowly scoped interstitial milestone before the currently blocked real-data Phase 1B PR 6.

[Current handoff](../agent-handoff/HANDOFF.md) · [Phase 1B protocol and 23 decisions](PHASE_1B_RESEARCH_PLAN.md) · [Pinned candidate revisions](../configs/phase1b-candidates.json) · [Existing simulated counts](../results/phase1b-fixtures/README.md)

## Purpose and boundary

We have validated the arithmetic on fictional inputs. Now determine **what the intended tokenizer and image-preparation code actually produces on CPU**, without loading SmolLM2 or SigLIP2 pretrained weights. In particular, distinguish observed text token IDs, observed image tensors and tiles, computed projection sequence length, and anything still requiring an integrated model.

Russell authorizes **only** these actions for this milestone:

- Read/download the **specific pinned SmolLM2-1.7B base tokenizer files and associated small configuration** from `HuggingFaceTB/SmolLM2-1.7B` at `effd688a12921b4cc83e3312b6feb579f70f9c71`. Candidate names: `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.json`, `merges.txt`, `config.json`; fetch only files needed for the test.
- Read/download **small SigLIP2 processor/config files** (`preprocessor_config.json`, `config.json`) from `google/siglip2-so400m-patch16-512` at `ceea1cba8130d8271436da4828633198c176a775`.
- Inspect/download relevant **source code only** from `huggingface/nanoVLM` at `4e0c0961846135c2217f95e54cb4c2d66eb55e42`, including `data/processors.py`, `data/custom_transforms.py`, `data/collators.py`, `models/config.py`, `models/modality_projector.py`, and `models/vision_language_model.py` as needed.
- Reuse an already installed CPU environment where possible. Run small fictional images and labels only. Total **new network download must stay at or below 100 MB** across assets and any newly fetched dependencies; preflight advertised sizes and record exact transferred bytes. Stop rather than automatically retrieving a large dependency.

**Not authorized:** model weights of any type (`.safetensors`, `.bin`, `.pt`, `.gguf`), `AutoModel.from_pretrained`, actual model inference/training, dataset/OmniDocBench downloads, new cloud storage or Drive/WSL2 transfers, Colab runs, GPU/H100/Modal allocation, real-data pilot execution, or expanding a blocked source's permissions. Do not set `trust_remote_code=True` or run downloaded repository code without review. Use allowlisted file retrieval at fixed SHAs and local/offline loading thereafter. Keep downloaded caches out of Git and Drive. No new spending is approved.

## Why this check matters (source inspection; **not** observed parity)

Our proposed [SmolOCR config](../configs/model.yaml) uses 512-pixel tiles, 16-pixel patches and a **2×2 merge**, giving `(512 / 16 / 2)² = 256` proposed visual positions per tile. [Our helper](../src/smolocr/model/tokens.py) and [fictional meter](../src/smolocr/measurement.py) count these positions and assume one position per image tag. They count fictional UTF-8 bytes as text tokens; these are explicitly **not** SmolLM2 token IDs.

At the pinned nanoVLM revision, [`models/config.py`](https://github.com/huggingface/nanoVLM/blob/4e0c0961846135c2217f95e54cb4c2d66eb55e42/models/config.py) has a **different upstream default**: `mp_pixel_shuffle_factor=4` and `mp_image_token_length=64`, plus other smaller backbone defaults. Its [projector](https://github.com/huggingface/nanoVLM/blob/4e0c0961846135c2217f95e54cb4c2d66eb55e42/models/modality_projector.py) reduces patch grids by that factor. **This does not prove SmolOCR's deliberate 2×2 configuration is wrong.** It means we must verify the planned override, the exact projector configuration, the special-token registration and the number of placeholders before treating the earlier 256-position simulation as training truth.

The same pinned source uses [`DynamicResize` and `GlobalAndSplitImages`](https://github.com/huggingface/nanoVLM/blob/4e0c0961846135c2217f95e54cb4c2d66eb55e42/data/custom_transforms.py) rather than simply padding every original image at top-left. [Our fixture image function](../src/smolocr/measurement.py) uses top-left padding and nearest-neighbor overview as a **simulation**. Compare actual resize/interpolation, grid, overview, ordering, pixel values and tensor shape to both the intended adapter and the [pinned upstream processor code](https://github.com/huggingface/nanoVLM/blob/4e0c0961846135c2217f95e54cb4c2d66eb55e42/data/processors.py). A Hugging Face SigLIP2 preprocessor config is not, by itself, evidence that our custom tiled pipeline behaves the same way.

## Codex implementation and independent review assignment

1. **Preflight and provenance.** From current merged `main`, verify the pins and upstream file identities, list only permitted files and sizes, stop if any required file is unknown or if aggregate downloads (including new dependencies) exceed 100 MB. Record fetched file SHA-256, actual download bytes, runtime versions, exact Git revision, and **no weight retrieval**. No asset files or credentials in Git.
2. **Token IDs, not bytes.** Load tokenizer locally and offline. Register the candidate nanoVLM `extra_special_tokens` exactly as intended for SmolOCR; compare with the *base* tokenizer without additions. Measure `OCR:`, `Table:`, `Formula:`, fictional ASCII/Unicode text, HTML, LaTeX, boundary cases and different joined prompt/answer arrangements. Inspect BOS/EOS/PAD, `add_special_tokens`, any chat-template defaults, adjacent-token re-tokenization and whether `<|image|>`, `<|global_image|>` and `<row_i_col_j>` each encode as one atomic token. Record complete assembled sequence lengths and untruncated labels, not just separate components. Distinguish a hypothetical assembly from an actual tested collator.
3. **Images, no model weights.** Compare the pinned SigLIP2 processor configuration with nanoVLM's image-transforms path and the actual *intended SmolOCR* overrides. Run generated asymmetric test images around tile boundaries: 511/512/513 pixels, 1024×512, 1024×1536, portrait and extreme ratios. Record original/resized dimensions, interpolation, crop/tile count, overview location, tile order, output tensor shape and checksums of deterministic produced data. Confirm whether pad/resize/normalization/tiling assumptions match. If a required transform cannot run under the approved assets and 100 MB budget, flag it **unverified** and stop rather than improvising behavior.
4. **Vision-vector accounting.** Use configuration and small synthetic tensors where safe to check projection dimensions under both upstream 4×4 and proposed SmolOCR 2×2 merge. Verify **the intended implementation**, not just a formula. Explicitly label vision vectors as *inferred from shape* until actual pretrained visual embeddings are produced (not authorized). Never instantiate or fetch a pretrained backbone.
5. **Context-budget tests.** Produce deterministic fixture reports around 4,096 positions, separately recording prompt, tags, image placeholders, boundaries and full answer. Revisit the prior 3,000-total versus 3,000-answer example. No silent truncation; report overflows, invalid inputs, missing specials or unknown behavior as findings. Do not claim real dataset overflow rates.
6. **Evidence and PR review.** Codex creates a new **implementation/results PR** with CPU-only scripts, regression tests, a machine-readable diagnostic report, asset manifest (hashes/sizes only), reproducibility commands and documented limitations. Preserve the previous simulated evidence. Update `results/README.md` with findings, `notebooks/README.md` with a worked educational explanation, `docs/learning-log.md` and `agent-handoff/HANDOFF.md`; keep the root README narrative untouched except for a narrow verified progress update if necessary. Distinguish what Codex observed on CPU from upstream source inspection and from untested assumptions.

### Acceptance checklist

- All downloads allowlisted and audited; aggregate new transfer **≤100 MB**; no weight/model/dataset files, no GPU/Drive/Colab/Modal.
- Exact pinned source revisions and SHA-256 for locally downloaded bytes; no ambiguous upgrades.
- Tokenizer reports actual token IDs and counted special markers for representative fictional examples, or explicitly records a blocker.
- Image path outputs dimensions/tile ordering with tested boundaries, or records an explicit blocker.
- Reports are deterministic and distinguish `observed_cpu`, `inferred_configuration` and `unverified`; original simulated rows remain labeled `simulated`.
- Existing tests still pass, new tests cover invalid/overflow/reproducibility paths, and independent review can reproduce locally.
- No training readiness or real-data clearance claimed; future PR 6 remains **blocked**, and the separate 5k–10k pilot, A100 rehearsal and H100 budget remain **unapproved**.

## Handoff after this milestone

With actual component observations reviewed and merged, Russell and ChatGPT will revisit the impact on model geometry, context budget and training-data filtering; **then** choose one bounded real source for permission/mapping review before Phase 1B PR 6. Do not start source acquisition by implication.
