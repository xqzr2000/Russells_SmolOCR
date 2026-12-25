# Phase 1 — Dataset and storage permissions ledger

**All real training sources still need review. OmniDocBench is held out.** An online description or code repository license does **not** establish unrestricted rights for every source file, image, generated crop, label or derivative. Do not download, bulk cache to Google Drive, publish, or use a source for training merely because it appears below. The implementing agent must verify precise releases and source terms, then Russell approves the relevant action. Keep the audit here; do not place licensed content in Git.

[Detailed implementation contract](PHASE_1A_DATA_ENGINEERING.md) · [Phase 1B source-by-source rights review](PHASE_1B_RESEARCH_PLAN.md) · [Current handoff](../agent-handoff/HANDOFF.md)

| ID | Intended task | Official source | Exact revision / subset | Data/image rights and attribution | Local pilot | Drive storage | Publication | Reviewer / date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `synthetic_lines` | Stage 1 text | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [local renderer](../src/smolocr/data/validate.py) tested on fictional text | **Not pinned** | **Not reviewed**, incl. upstream text/font terms | needs_review | needs_review | needs_review | — |
| `synthetic_blocks` | Stage 2 text | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [local renderer](../src/smolocr/data/validate.py) tested on fictional text | **Not pinned** | **Not reviewed** | needs_review | needs_review | needs_review | — |
| `olmocr_pages` | Stage 2 document pages | [olmOCR-mix-1025](https://huggingface.co/datasets/allenai/olmOCR-mix-1025) | **Not pinned** | Card labels dataset ODC-BY and research/educational intended use; **review source PDF/page rights separately** | needs_review | needs_review | needs_review | — |
| `pubtabnet` | Stage 2 tables | [IBM PubTabNet](https://github.com/ibm-aur-nlp/PubTabNet) | **Not pinned** | **Review annotations and underlying document-image rights separately** | needs_review | needs_review | needs_review | — |
| `unimer` | Stage 2 math | [UniMERNet](https://github.com/opendatalab/UniMERNet) | **Not pinned** | Code repo states Apache-2.0; **verify UniMER-1M data/image terms independently** | needs_review | needs_review | needs_review | — |
| `omnidocbench_v1_5` | **Held-out evaluation only** | [Pinned evaluation method](PHASE_0A_EVALUATION.md) | `91fe284bbfacfa687959ae3eb00846ca852aa907` | Card restricts research use; benchmark held out; **not training data** | eval only | needs_review | no redistribution approved | Phase 0A evidence |

**The official links above are research starting points, not authorization.** Source-specific subsets may have different restrictions. When an entry is verified, record: exact dataset commit/revision and file SHA-256s, split/subsets, license URLs and version reviewed, attribution, permitted usage and Drive retention, source-PDF/image restrictions, redistribution limits, evidence links, review date and Russell's explicit authorization. Distinguish **rights verified** from **download authorized** and **cached successfully**.

## Local CPU approval format

On December 24, 2026, Codex tested the [five fictional ticket rows](../tests/fixtures/data/lines.jsonl) with a [fixture-only JSON record](../tests/fixtures/data/permissions.json). The fixture uses locally authored strings and Pillow's built-in default font. No FineWeb-Edu text or external images were used. All real-source decisions above remain unchanged. The project did not retrieve any upstream files to establish new rights.

Keep the human review here. The CLI reads a **single separate JSON object** for the approved local export via `--license-ledger`. It never treats this Markdown template as permission. See [LicenseRecord](../src/smolocr/data/schema.py) for exact field names and the [adapter contract](phase1a-example/README.md#input-contract-for-a-later-authorized-export) for the paired input.

- Pin the reviewed source ID and exact 40-hex commit or 64-hex digest, subset, permitted splits, publisher, provenance, terms, attribution, storage limits, reviewer and ISO date. Reserve `fiction-v1` for generated tests.
- Bind the local export by setting `index_sha256` to `digest(sorted(rows, key=canonical))` from [schema.py](../src/smolocr/data/schema.py). Each supplied image also needs its own file SHA-256 in the row. A changed target invalidates the index approval.
- Only after Russell's source decision and rights review may a real local record state `decision=allowed_for_local_pilot` and `underlying_rights=reviewed_local_processing_allowed`. The JSON is a trusted operator input. The CLI checks its contents and scope. It cannot authenticate the reviewer or establish legal rights.
- Do not copy the demo approval onto real data. Keep exact download approval, permitted derivatives, cloud retention, publication and training decisions separate in the human review below. No build grants any of these permissions.

## Per-source review record (copy for each approved build)

```yaml
source_id: ""
upstream_url: ""
pinned_revision: ""             # mandatory
subset_and_split: ""
source_items_checked: 0
license_name_or_unknown: ""
license_url: ""
underlying_image_rights: "needs_review"
attribution_required: ""
redistribution: "needs_review"
local_processing_allowed: "needs_review"
drive_cache_allowed: "needs_review"
training_allowed: "needs_review"
published_artifacts_allowed: "needs_review"
benchmark_overlap_policy: "blocked_until_checked"
reviewed_by: ""
reviewed_at: ""
russell_download_approval: false
russell_drive_approval: false
notes: ""
```

**GitHub contains metadata and educational diagrams only.** Keep actual reviewed source data in separately approved local/Drive locations, with hashed manifests and access restrictions, not in the repository.
