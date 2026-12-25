# Phase 1 — Dataset and storage permissions ledger

**All real training sources still need review. OmniDocBench is held out.** An online description or code repository license does **not** establish unrestricted rights for every source file, image, generated crop, label or derivative. Do not download, bulk cache to Google Drive, publish, or use a source for training merely because it appears below. The implementing agent must verify precise releases and source terms, then Russell approves the relevant action. Keep the audit here; do not place licensed content in Git.

[Detailed implementation contract](PHASE_1A_DATA_ENGINEERING.md) · [Phase 1B source-by-source rights review](PHASE_1B_RESEARCH_PLAN.md) · [Current handoff](../agent-handoff/HANDOFF.md)

## Phase 1B source review

**December 25, 2026 UTC · Codex · public metadata only.** Russell and ChatGPT scoped this [review](PHASE_1B_RESEARCH_PLAN.md). All five training sources remain `needs_review`. Each scope below is a candidate for investigation. No source, subset, transfer, training run or publication has been approved. [Pinned metadata and published hashes](../results/phase1b-readiness/releases.json) · [Isolation plan and CPU evidence](../results/phase1b-readiness/README.md) · [Mapping tests](../tests/test_source_readiness.py).

| Source | Candidate scope | First missing evidence | Local pilot | Train / derive | Drive / WSL2 copy | Publish |
| --- | --- | --- | --- | --- | --- | --- |
| `synthetic_lines` | FineWeb-Edu `87f0914`, sample-10BT train, Stage 1 | Permission for selected text and one-line transformation | needs_review | needs_review | needs_review | needs_review |
| `synthetic_blocks` | Same release, separately selected blocks, Stage 2 | Passage rights, document groups and line-break fidelity | needs_review | needs_review | needs_review | needs_review |
| `olmocr_pages` | Ai2 olmOCR-mix-1025 `d3c0450`, 00_documents train | Original PDF terms, page identity and target policy | needs_review | needs_review | needs_review | needs_review |
| `pubtabnet` | IBM 2.0.0 documentation, linked archive `06963b1`, train only | License conflict, article terms and actual cell schema | needs_review | needs_review | needs_review | needs_review |
| `unimer` | UniMER-1M archive `2343ddd`, train only | Positive component provenance, HME100K exclusion | needs_review | needs_review | needs_review | needs_review |
| `omnidocbench_v1_5` | [Pinned release](PHASE_0A_EVALUATION.md) `91fe284`, every split | Full page, crop and document-family coverage | Held out | Excluded | needs_review | No redistribution approved |

### Decisions to record separately

For **each** source, preserve release terms, original work identifiers, author and license notices, subset and split, exact byte limits, attribution plan, reviewer, date and evidence of Russell's decision. Public metadata links below were checked on December 25. Recheck changing terms before any later use.

1. **Acquisition and local processing.** Specify the files and any server-side selection, compressed transfer, extraction ceiling, local lifetime, deletion and failure handling. Verify actual bytes against published digests. Only then bind a reviewed export with the [local approval format](#local-cpu-approval-format). A database license or an available URL alone cannot do this.
2. **Derivatives and training.** Review cropping, rendering, transcribing, correcting, distributing derived labels and training separately. Keep provenance and changed-file notices. A CPU review decision leaves `training_cleared=false`.
3. **Retention and transfers.** Specify each permitted location, duration, access list and deletion record. Review prepared Drive bundles separately from local WSL2 review copies. No raw cache by default. A copy served over a home network needs its own privacy check. The current app accepts fictional examples only.
4. **Publication.** Review each image, text excerpt, label, proposed edit, screenshot, statistic and model release by intended audience and use. Keep raw source material and private URLs out of Git. Publish only cleared summaries with required attribution. Flag unresolved terms for the publisher or qualified review.

### FineWeb-Edu · two tasks share one text source

[Hugging Face's release card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/README.md) identifies v1.4.0 and ODC-By 1.0. The smallest named random sample, `sample-10BT`, spans 14 Parquet files totaling 28,518,193,415 bytes. It is a candidate sampling frame. Taking the first shard would change that frame. [Live schema](https://datasets-server.huggingface.co/info?dataset=HuggingFaceFW%2Ffineweb-edu&config=sample-10BT) reports 9,672,101 train rows. Recheck schema at the pinned revision.

[ODC-By §§2.4 and 4](https://opendatacommons.org/licenses/by/1-0/) distinguishes database rights from independent rights in its contents. Retain dataset name, source, applicable notices and license link. Review public database and produced-work notices separately. The card also invokes [Common Crawl terms](https://commoncrawl.org/terms-of-use), which flag separate website terms. Trace each document to its origin, review permitted copying, rendering and training, and screen for personal information. Generating a picture locally still copies the passage. Exclude unresolved documents without substituting another source.

- **Shared identity.** Map native `id`, `dump`, `url` and `file_path` to private provenance. Derive stable row IDs with text offsets. Use a shared document-family key across lines, blocks, crawl versions and splits. Keep original text hashes and record any normalization before selecting a label.
- **Lines.** Take a traceable, approved span of `text` with no newline. Preserve punctuation and spaces. Compare the rendered image and exact label. Count unsupported glyphs as rejections.
- **Blocks.** Preserve the selected passage, ordering and LF breaks. Record any wrapping and compare the full block visually for clipping. [The renderer](../src/smolocr/data/validate.py) accepts printable ASCII and LF only, with 512 characters per line, 8,192 total and a maximum 4,096 pixels per side. Report selection bias by task.

**Font check.** The installed Pillow 13.0.0 [default font implementation](https://github.com/python-pillow/Pillow/blob/293218ad059d994baf1777d882911bed6a49704a/src/PIL/ImageFont.py#L1095) uses a limited Aileron Regular. At 20 px, the embedded font identified Sora Sagano, version 1.102 and “No Rights Reserved.” The [designer's page](https://dotcolon.net/fonts/aileron/) links [CC0](https://creativecommons.org/publicdomain/zero/1.0/) in its license metadata. Preserve the exact subset digest and [Pillow MIT-CMU notices](https://github.com/python-pillow/Pillow/blob/293218ad059d994baf1777d882911bed6a49704a/LICENSE) for applicable software copies. Confirm the runtime font before generating any approved export. The font evidence leaves passage rights open.

### olmOCR-mix-1025 · an extracted page can lose its parent

[Ai2's card](https://huggingface.co/datasets/allenai/olmOCR-mix-1025/blob/d3c045014fac170a5af53d953a6d72071a023c60/README.md) names ODC-BY, research and educational use and [Ai2's guidelines](https://allenai.org/responsible-use). Confirm the applicable license version, preserve Ai2 attribution and notices, and check each original PDF's license, privacy and derivative rights. The 00_documents training metadata file is 338,365,419 bytes. Its 54 PDF archives total 51,030,637,421 bytes. Other configurations and eval stay outside this candidate. The publisher's [preparation utility](https://github.com/allenai/olmocr/blob/f7cfe4c22098b154c76b6ec950d1c0a464eecf8d/olmocr/data/prepare_olmocrmix.py) defaults to **0225**. Using that default would change releases.

- [Live schema](https://datasets-server.huggingface.co/info?dataset=allenai%2FolmOCR-mix-1025&config=00_documents) lists `id`, `url`, `page_number`, `pdf_relpath`, rotation fields and `natural_text`. Verify each join to an archive member and the original document. Hash extracted single-page PDF bytes and parent PDF bytes separately. Use verified parent identity for grouping. Never pass the extracted digest off as the original `pdf_sha256`. If the parent hash or one-based page cannot be established, block that mapping.
- **DPI unresolved.** A PDF page has physical dimensions. The rasterization setting determines pixel size. Record renderer/version, page box, rotation and actual integer DPI. Compare expected dimensions (points × DPI ÷ 72) with output before accepting an opaque PNG/JPEG and its SHA-256. The adapter requires a pre-rendered page. No DPI was inferred or chosen.
- The card describes GPT-4.1 transcriptions with HTML tables, math delimiters and image descriptions. Preserve `natural_text` verbatim, verify completeness and reading order, and resolve whole-page mixed markup versus SmolOCR's plain text crop task before accepting labels. A page target cannot supervise an arbitrary subcrop.

### PubTabNet · conflicting license and field names

[IBM's 2.0.0 documentation](https://github.com/ibm-aur-nlp/PubTabNet/blob/8ffde9024bd331f5a61c3c549fdf30dd3c3e43a5/README.md) points to [ajimeno/PubTabNet](https://huggingface.co/datasets/ajimeno/PubTabNet/blob/06963b1af16203f4633c718e2c50109eb57ed658/README.md). Its one archive is 11,244,059,914 bytes, already **506,641,674 bytes over 10 GiB** before extraction. Confirm version equivalence, train-only selection and a separately approved bounded access method. The prep limit is distinct from an acquisition budget.

- [IBM's license](https://github.com/ibm-aur-nlp/PubTabNet/blob/8ffde9024bd331f5a61c3c549fdf30dd3c3e43a5/LICENSE.md) specifies [CDLA Permissive 1.0](https://cdla.dev/permissive-1-0/) for annotations. The linked repository declares [CDLA Sharing 1.0](https://cdla.dev/sharing-1-0/). Both address notices, attribution and identifying changed files. Sharing §3.1 requires published data and enhanced data under that agreement. Resolve which grant covers which files before use. Distinguish computational results from distributed labels or shards.
- IBM disclaims ownership of images. The [PMC Open Access Subset](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/) instructs readers to check individual licenses. Recover the article ID, applicable license, author credit and table-specific third-party exceptions. Verify training, edits and copies independently.
- Join `filename` to exactly one image within train. Preserve `imgid` as a string and group by verified parent article. Both READMEs show `html.cell`. [IBM's formatter](https://github.com/ibm-aur-nlp/PubTabNet/blob/8ffde9024bd331f5a61c3c549fdf30dd3c3e43a5/examples/utils.py) and [our converter](../src/smolocr/data/sources.py) expect `html.cells`. Verify the actual schema before choosing a mapping. Match one cell per closing td in structure order, including empty cells. Check optional nonempty boxes, spans, escaping and visible cell text. Reject ambiguous or unmatched inputs. Keep validation and test families out.

### UniMER-1M · prove component membership

[OpenDataLab's UniMERNet documentation](https://github.com/opendatalab/UniMERNet/blob/5a2c80d96b1d2dba447ff18d873e5fb73ba03c35/README.md) links the [wanderkid dataset card](https://huggingface.co/datasets/wanderkid/UniMER_Dataset/blob/2343ddd963290469da36ca83e3a56c66e068add9/README.md). Both indicate [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Preserve applicable license, attribution, modification and NOTICE requirements under §4. Confirm each contributed component's scope separately.

- Only `UniMER-1M.zip` (1,983,641,138 bytes) is a candidate. Exclude UniMER-Test. The published training composition lists Pix2tex, arXiv, CROHME and 74,502 HME100K examples. A copyright footnote directs users to obtain HME100K separately. **Never obtain or include HME100K.** The footnote does not verify archive contents. Require positive member-to-source evidence, since the [local name check](../src/smolocr/data/sources.py) cannot detect renamed or unmarked items.
- Establish provenance and permissions for [Pix2tex's upstream materials](https://github.com/lukas-blecher/LaTeX-OCR/blob/5c1ac929bd19a7ecf86d5fb8d94771c8969fcb80/README.md), [each arXiv work](https://info.arxiv.org/help/license/reuse.html) and CROHME handwriting, including consent and reuse terms. Quarantine any unknown origin.
- The [training config](https://github.com/opendatalab/UniMERNet/blob/5a2c80d96b1d2dba447ff18d873e5fb73ba03c35/configs/train/unimernet_base_encoder6666_decoder8_dim1024.yaml) refers to UniMath1M. The [loader](https://github.com/opendatalab/UniMERNet/blob/5a2c80d96b1d2dba447ff18d873e5fb73ba03c35/unimernet/datasets/datasets/formula.py) indexes an equation list by numeric PNG stem. Verify member names, index base, missing lines, duplicates and exact pairing before export. Use a component-qualified ID and parent paper or writer family, preserve LaTeX backslashes, braces and spacing, and visually check symbols. Count unreadable images as failed attempts. The loader's next-image fallback would hide failures.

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
file_inventory_and_hashes: ""  # Link the private manifest, distinguish published and verified hashes
transfer_and_extraction_limits: ""
native_mapping_evidence: ""
license_name_or_unknown: ""
license_url: ""
underlying_image_rights: "needs_review"
underlying_text_rights: "needs_review"
derivatives_allowed: "needs_review"
attribution_required: ""
redistribution: "needs_review"
local_processing_allowed: "needs_review"
drive_cache_allowed: "needs_review"
wsl2_review_copy_allowed: "needs_review"
retention_access_and_deletion: ""
training_allowed: "needs_review"
published_artifacts_allowed: "needs_review"
benchmark_overlap_policy: "blocked_until_checked"
reviewed_by: ""
reviewed_at: ""
russell_download_approval: false
russell_drive_approval: false
russell_wsl2_copy_approval: false
russell_training_approval: false
notes: ""
```

**GitHub contains metadata and educational diagrams only.** Keep actual reviewed source data in separately approved local/Drive locations, with hashed manifests and access restrictions, not in the repository.
