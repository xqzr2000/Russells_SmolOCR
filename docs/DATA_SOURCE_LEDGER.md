# Phase 1 — Dataset and storage permissions ledger

**Template for Phase 1A; all entries currently `needs_review`.** An online description or code repository license does **not** establish unrestricted rights for every source file, image, generated crop, label or derivative. Do not download, bulk cache to Google Drive, publish, or use a source for training merely because it appears below. The implementing agent must verify precise releases and source terms, then Russell approves the relevant action. Keep the audit here; do not place licensed content in Git.

[Detailed implementation contract](PHASE_1A_DATA_ENGINEERING.md) · [Current handoff](../agent-handoff/HANDOFF.md)

| ID | Intended task | Official source | Exact revision / subset | Data/image rights and attribution | Local pilot | Drive storage | Publication | Reviewer / date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `synthetic_lines` | Stage 1 text | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), renderer to be implemented | **Not pinned** | **Not reviewed**, incl. upstream text/font terms | needs_review | needs_review | needs_review | — |
| `synthetic_blocks` | Stage 2 text | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), renderer to be implemented | **Not pinned** | **Not reviewed** | needs_review | needs_review | needs_review | — |
| `olmocr_pages` | Stage 2 document pages | [olmOCR-mix-1025](https://huggingface.co/datasets/allenai/olmOCR-mix-1025) | **Not pinned** | Card labels dataset ODC-BY and research/educational intended use; **review source PDF/page rights separately** | needs_review | needs_review | needs_review | — |
| `pubtabnet` | Stage 2 tables | [IBM PubTabNet](https://github.com/ibm-aur-nlp/PubTabNet) | **Not pinned** | **Review annotations and underlying document-image rights separately** | needs_review | needs_review | needs_review | — |
| `unimer` | Stage 2 math | [UniMERNet](https://github.com/opendatalab/UniMERNet) | **Not pinned** | Code repo states Apache-2.0; **verify UniMER-1M data/image terms independently** | needs_review | needs_review | needs_review | — |
| `omnidocbench_v1_5` | **Held-out evaluation only** | [Pinned evaluation method](PHASE_0A_EVALUATION.md) | `91fe284bbfacfa687959ae3eb00846ca852aa907` | Card restricts research use; benchmark held out; **not training data** | eval only | needs_review | no redistribution approved | Phase 0A evidence |

**The official links above are research starting points, not authorization.** Source-specific subsets may have different restrictions. When an entry is verified, record: exact dataset commit/revision and file SHA-256s, split/subsets, license URLs and version reviewed, attribution, permitted usage and Drive retention, source-PDF/image restrictions, redistribution limits, evidence links, review date and Russell's explicit authorization. Distinguish **rights verified** from **download authorized** and **cached successfully**.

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
