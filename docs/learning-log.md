# Learning log

One entry per working session, about 15 lines: what ran, what was found, what changed. Newest first.

## 2026-12-29 · What was missing from the totals?

- Russell chose to tell the story through two misleading summaries. The [learning guide](../notebooks/README.md#8-what-did-the-summary-leave-out) asks readers to work out a template index and then spot the difference between an update and a stop event.
- Codex linked [the three Colab reading copies, original file hashes and reviewed evidence](../results/colab-2026-12-29/README.md). The failed verdict remains visible beside the recovered metrics. The revised counts come from the later CPU check. No new model run took place.

## 2026-12-29 · Reading a failed Colab summary

- Codex [reviewed the exported evidence](STEP2_PREFLIGHT_REVIEW.md). The GPU runner wrote three updates and a final counter record. A summary that treated all four as losses crashed.
- The 17-tile image belongs in the overflow audit. The model must still refuse to generate from it. All 17 preprocessing checks passed on CPU after fixing that distinction and the patch-order probe.
- A temporary vision wrapper and a mislabeled image limit the L4 evidence. A direct inference check is still due.

---

## 2026-12-29 · A balanced task count hid missing templates

- The Colab agent generated 1,200 images. Codex reproduced the small checksum and found that using the same counter to select task and template forced every training formula to be a sum.
- The [revised CPU generator](STEP1C_FIXTURES.md) rotates through each task's families separately. All 1,200 local images passed, and each split used all nine reachable spatial tags. Full independent Colab replay and benchmark isolation are open.

## 2026-12-28 · Can an interrupted update sequence be reproduced?

- After Russell merged [PR #41](https://github.com/xqzr2000/Russells_SmolOCR/pull/41), Codex built a [bounded CPU replay](STEP1A_CPU.md) with random backbones and solid-color tiles.
- One run took three steps. A second stopped after the first and restored into a fresh model. The final adapter, tag rows, optimizer states and next-token scores matched exactly.
- The first image used two local tags. The next two used only the overview. The local rows stayed fixed on those later steps because their optimizer has neither momentum nor weight decay.
- Two unequal answer lengths also exposed a useful test. Weighting the loss by supervised tokens made accumulated gradients agree with a combined batch within tolerance.
- The exercise checks how the code handles interruptions. The color blocks contain no writing and give no OCR accuracy evidence.
- Next comes review and a locked Colab CPU replay at the merged SHA. No GPU, asset downloads or paid compute.


## 2026-12-28 · What we can do before the H100 budget

- Russell has Colab compute but no H100 budget yet. Claude checked `main` at `cc69b11` and found that code and cleared data hold us back, not compute. The joined model cannot run on a GPU yet, and there is no training loop.
- Russell chose to train the adapter first on simple images we generate ourselves. That avoids waiting for source permissions. It can show that the model learns, not that it reads real documents.
- Russell shared the private Phase 0B run folder. All 19 files matched the committed checksums. Claude exported [per-image scores](../results/phase0b/scores.csv) without any model answers, and tests confirm they reproduce the audited averages.
- Russell asked for less copying and pasting between agents. The [handoff](../agent-handoff/HANDOFF.md#whose-turn-is-it) now has a turn table, and [AGENTS.md](../AGENTS.md#pass-work-through-the-repo-not-through-russell) says how to pass work through the repo.
- No GPU, model downloads or paid compute.
- **Next:** ChatGPT plans step 1 with Russell.

## 2026-12-25 · Separating prompt construction from model execution

Codex implemented Russell and ChatGPT’s input-only tag design after #37, moved the perceptual hashing import into its caller so text validation runs independently, recorded both metadata-only weight digests, and passed four stand-in checks (missing Torch blocked the model tests in Codex's sandbox). With Russell's approval for CPU-only test dependencies, Antigravity fixed a padding-side policy mismatch in `fixture()` and one Ruff `B023` warning in `tests/test_connection.py` without changing `src/smolocr/`, then verified all nine random-weight CPU checks (`torch 2.16.0+cpu`, `transformers 5.27.1`), full `pytest` (246 passed, 19 expected offline/optional skips), locked `uv` `pytest` (239 passed, 9 skipped), and Ruff on a clean checkout. Real-tokenizer parity and pretrained model bytes remain unverified; USD 0 paid compute.

## 2026-12-25 · What would break when we connect the model

- Russell asked Claude to review all the work before we connect SigLIP2, the adapter and SmolLM2. [Findings and evidence](../agent-handoff/reviews/2026-12-25-before-connecting-the-model.md). CPU only, with random weights and a stand-in tokenizer.
- The preprocessing and loss shift held up. Four gaps would stop an L4 session: no joined model, a vocabulary 66 tokens too small, mismatched number formats and unpinned weight files.
- New tile tags start almost identical by default, and adapter-only training would freeze them that way. This and the adapter's missing LayerNorm are open decisions.
- The locked suite ran in full, which was not possible offline for PRs #31 and #33: 238 passed, 18 skipped for the missing tokenizer cache. Ruff passed. No model or dataset downloads, and USD 0 paid compute.
- **Next:** ChatGPT and Russell plan a CPU-only connection PR. The L4 check, the 8 GB download and all training still need approval.

## 2026-12-25 · Predict the first digit from the newline

- Russell and ChatGPT chose the [6B contract](PHASE_1B_PREPROCESSING_CONTRACT.md) after [PR #31](https://github.com/xqzr2000/Russells_SmolOCR/pull/31). Codex implemented it after [PR #32](https://github.com/xqzr2000/Russells_SmolOCR/pull/32) merged. [CPU evidence](../results/phase1b-preprocessing/README.md) · [prediction walkthrough](../notebooks/README.md#which-position-predicts-the-first-answer-token).
- All 56 emitted tiles matched SigLIP2 normalization within 0.000001. On a fictional portrait page, a four-local-tile cap saved 514 positions but left the 3,000-token answer 195 over budget. The two-tile comparison fit at half the original width and height. Legibility is unknown.
- Joining two newlines can collapse the prompt and answer boundary. Separate encoding kept both. The loss check predicted the first digit from the prefix and EOS from the last digit, with identical results for left and right padding.
- The 75 focused tests included both offline replays. The broader run had 160 passes and six skips. Locked sync stopped before pytest and Ruff. Zero new asset or dependency downloads and USD 0 paid compute.
- **After review and merge**, consider one bounded source for permissions and mapping. The real pilot, transfers and training remain blocked.

## 2026-12-25 · A resize setting used the entire context

- After [PR #30](https://github.com/xqzr2000/Russells_SmolOCR/pull/30), Codex checked real tokenizer IDs and image preprocessing on fictional inputs. [CPU evidence and reproduction](../results/phase1b-parity/README.md) · [worked example](../notebooks/README.md#how-can-one-square-become-17-tiles).
- The same square produced one tile or 17. At 256 placeholders per tile plus tags, 17 need 4,369 positions before any text. Both the upstream 64 and proposed 256 outputs held on synthetic patch tensors. The pretrained path remains open.
- Three thousand letters A produced 375 IDs. A controlled 3,000-token answer on seven tiles gave 4,804 positions. The collator discarded it. Even joining the prompt and answer changed some IDs.
- Two hash seeds reproduced the report. 44 focused tests passed. The broader environment passed 146 with five skips. Locked sync and Ruff remained blocked offline. Recorded files totaled 92,645,136 bytes plus the repository checkout. No weights, real data or paid compute.
- **Next for Russell and ChatGPT.** Review resizing, normalization, grouping and answer boundaries before choosing a source to examine. No filter or training configuration changed.

## 2026-12-25 · The first review on a real phone

- Russell reviewed the 20 fictional cards on his iPhone over home Wi-Fi on December 24, Pacific time. Claude scored his backup export against the fixture generator's known answers. [Results](../results/phase1b-review/README.md#russells-iphone-check).
- 19 of 20 judgments matched. He caught 9 of the 10 wrong labels and marked no correct label Incorrect. The miss was a tilted table where the image shows 81 and the label says 82.
- Both blind repeats agreed with the first pass, but neither drew the missed card. All nine proposals gave the number in the image. One is confirmed and eight wait for a Verification pass.
- The first session recorded `local-reviewer` and the second `Russell`. Set `SMOLOCR_REVIEWER` before a real review so one person's history stays under one name. No real data, Colab, Drive or GPU. Additional cost USD 0.

## 2026-12-25 · The ninth attempt had no label

- Codex tested a [guarded CPU rehearsal](../results/phase1b-pilot/README.md) after [PR #25](https://github.com/xqzr2000/Russells_SmolOCR/pull/25). Of 25 fictional attempts, 23 had valid lengths and 22 reached shards. The duplicate had a length. The blank and malformed HTML did not. The long page stayed measurable at 4,805 simulated positions.
- A pause after attempt nine preserved the blank rejection. Sixteen more attempts produced the same 32 data and report files as the uninterrupted run. The [receipts](../results/phase1b-pilot/receipt.json) and available resources vary between runs. The tests reject a damaged pause and stop a sleeping worker at the deadline.
- We kept all 66 candidate pairs. The collision test enumerated all 10,011, recovering the 11 beyond the earlier limit. A complete list still needs human review. [Which examples count?](../notebooks/README.md#which-examples-count)
- **Next.** Discuss the blocked sources and genuine component approvals with ChatGPT. The [fixture notebook](../notebooks/phase1b/04_SmolOCR_Phase1B_Guarded_CPU.ipynb) defaults off. No source retrieval, Colab, Drive or GPU. Additional Modal cost USD 0.

## 2026-12-25 · When 10,000 reviewed pairs would still leave a gap

- Codex followed [PR #24](https://github.com/xqzr2000/Russells_SmolOCR/pull/24) with a [public source review](DATA_SOURCE_LEDGER.md). All five sources remain blocked. IBM’s annotation license and the linked archive’s license tag disagree. The README uses `cell` while the formatter uses `cells`. A [fictional test](../tests/test_source_readiness.py) showed which form our converter accepts.
- The [release inventory](../results/phase1b-readiness/releases.json) matched the annotation digest and all 48 frozen page hashes against published metadata for 1,355 pages. No real files were processed. Benchmark coverage remains uncleared.
- The [CPU probe](../scripts/probe_review_pairs.py) took 11.98 seconds for 140,735,000 simulated comparisons. A separate 142-item collision case left 11 pairs without review details. Require all candidates to be accounted for before clearance.
- Full suite 184 passed, one optional Torch skip. Ruff passed. No data or model retrieval, Drive, Colab or GPU use. H100 spend USD 0. [Evidence](../results/phase1b-readiness/README.md) · [Explanation](../notebooks/README.md#could-the-model-have-seen-the-answer-before) · [Next assignment](../agent-handoff/HANDOFF.md).

## 2026-12-25 · Shared marimo commands across projects

- Russell chose [SideKick’s conventions](https://github.com/xqzr2000/YouTube-SideKick/tree/main/marimo) while keeping SmolOCR’s interface. Codex moved the notebook and CSS byte for byte, added the [index](../marimo/README.md) and [just recipes](../justfile), and updated the [setup guide](../marimo/README.md). Existing local review histories stay in place.
- The new directory name initially confused Ruff’s import sorting. Marking marimo as third-party preserved the notebook and its hash. The [current checksums](../results/phase1b-review/checksums.sha256) reflect the new paths and one changed line in the browser script.
- With just 1.60.0, `just label-app` replayed all 26 events in Chromium and `just nb` served the local editor. [Launcher tests](../tests/test_review_launch.py) checked the private address and password handling without serving a LAN session. The LAN recipe refused a wildcard address. WSL2 and Safari remain unverified.
- `uv run --locked --extra data --extra review pytest -q -rs` passed 178 tests with one optional Torch skip. `uv run --locked ruff check .` passed. No real data or GPU use. H100 spending USD 0.

## 2026-12-25 · Keeping an audit trail for a wrong OCR label

- Following [PR #22](https://github.com/xqzr2000/Russells_SmolOCR/pull/22), Codex built a [marimo app](../marimo/01_labeling.py) with [SQLite event history](../src/smolocr/review/store.py) for 20 fictional cards. Russell and ChatGPT planned the mobile and desktop workflow. SideKick supplied the one-tap pattern.
- Early browser taps exposed two problems. The rendered buttons needed live Python references and the page needed to refresh after its own callback. We now check the next card and saved events together.
- [Automated Chromium replay](../results/phase1b-review/README.md) exercised phone-sized touch input and a fresh desktop session. 26 actions covered 20 originals. Two blind repeats added no unique examples. A proposed change from 35 to 34 stayed quarantined after confirmation.
- [18 review tests](../tests/test_review.py) cover reversals, competing edits, private storage, preview safety and transactional restores. Full suite 170 passed, one optional Torch skip. Ruff passed. No GPU, real documents, model assets, Drive or Colab. H100 spend USD 0.
- [Lesson](../notebooks/README.md#why-keep-a-wrong-answer) · [Results](../results/README.md) · [Russell’s iPhone check](../marimo/README.md) pending after merge. [Next assignment](../agent-handoff/HANDOFF.md) covers rights and benchmark exclusion. Real label quality and human consistency are unknown.

## 2026-12-25 · What fits in 4,096 positions?

- Following [PR #21](https://github.com/xqzr2000/Russells_SmolOCR/pull/21), Codex built an [offline meter](../src/smolocr/measurement.py) and [27 tests](../tests/test_measurement.py). Russell chose to record nanoVLM `4e0c096` as a candidate and defer real tag and boundary rules. Only public metadata was checked.
- With a fixed answer, one extra pixel across the first tile boundary added 514 simulated positions. The image uses a second local tile and a global overview.
- We caught a unit ambiguity. The cost table includes the image in 3,000 positions. A stress test with 3,000 positions for the answer alone reached 4,805. An early miscount in the repeated letters led us to check both totals and the target size.
- [Eight fictional rows](../results/phase1b-fixtures/README.md) replayed byte for byte. Seven measured and one blank rejected. The full suite passed 152 tests with one optional Torch skip. Ruff passed. No assets, GPU, Drive or Colab use. H100 spend USD 0.
- [Worked example](../notebooks/README.md#what-does-3000-count) · [Results](../results/README.md) · [Next assignment](../agent-handoff/HANDOFF.md). The next tool checks human judgments. Real sequence lengths, source permissions and training clearance remain open.

## 2026-12-25 · Staged Phase 1B research, marimo labeling and human review plan

- Russell and ChatGPT reviewed merged Phase 1A CPU evidence (PRs #18–#20), the different Python-version hashes and educational writing. Russell chose **23 Phase 1B decisions**, documented in [the new research protocol](PHASE_1B_RESEARCH_PLAN.md). This planning discussion did **not** run new experiments.
- Codex's next assignments are CPU fixture tokenizer/vision accounting and a **marimo/SQLite** OCR labeling app, reusing SideKick's pattern. Russell will judge images on iPhone over trusted home Wi-Fi, correct text/HTML/LaTeX on WSL2 desktop, preserve original labels and blind-repeat 10% of reviews.
- Real sources remain individually blocked for licensing and retrieval approval. The initial CPU pilot is **up to 500 attempts** across five sources with **60-minute aggregate CPU processing** and **10-GiB temporary disk** ceilings; no silent image/target truncation or source substitution. Full benchmark exclusion remains essential.
- After Codex independently reviews initial results, Russell may separately authorize 5k–10k stratified attempts; inspect ≥200 unique examples/task or record incomplete, track source-specific quality/rights/overflows/resources, and keep Stage 1 cost modeling apart from Stage 2 mixture weighting.
- Seven proposed **review-only** milestone PRs with [a complete agent handoff](../agent-handoff/HANDOFF.md). Educational guides evolve when discoveries justify changes; root README story and original executed evidence are preserved. No new data, Google Drive upload, compute or training is authorized.

## 2026-12-25 · Teaching the decisions behind the scores

- Russell set the [writing responsibilities](WRITING_CONVENTIONS.md). Codex writes both educational READMEs when a milestone yields a meaningful finding. Russell reviews and merges, then periodically discusses lessons and research plans with ChatGPT. Only verified progress changes on the main README.
- The [results chart](../results/README.md#why-only-13-tables-were-comparable) follows the same 17 crops across two models. Four different crops failed conversion after wrapper removal. The 13 shared crops answer a narrower question than the full test set.
- Codex ran the [seat example](../notebooks/README.md#one-wrong-cell) on CPU. A wrong seat letter scored 1.0 on structure alone and 0.8889 when content counted. The example is fictional.
- In the [layout exercise](../notebooks/README.md#count-the-sequence-positions-by-hand), changing the width from 512 to 513 pixels added 514 positions under the proposed tiling rule. The next research question is how often large images and long answers occur together. No real-data pilot or GPU run took place.

## 2026-12-25 · Why a different checksum can still mean the same examples

- Russell ran the [Phase 1A CPU notebook](../notebooks/phase1a/03_SmolOCR_Phase1A_FixtureReplay_CPU.ipynb) on [merged PR #18](https://github.com/xqzr2000/Russells_SmolOCR/pull/18). It found the same three usable tickets, but the manifest and integrity hashes differed from the first build.
- A sample ID names a source item. A build ID records how it was prepared. The Python version enters the build ID, which is stored in every row. Each compressed metadata shard grew by two bytes. The two image archives matched exactly.
- Codex checked all four files in the supplied ZIP, then independently repeated the CPU suite and fixture on Python 3.12.14 and 3.13.18. Each matched its own 12 hashes and passed 125 tests with one optional Torch skip. [The review](../results/phase1a/README.md) records the corrected checksum transcription, environment differences and limits.
- The notebook wrote tiny logs to Drive. It left the runtime assigned at export. Final Colab billing is unknown. No GPU was needed. Reported Modal spend remains USD 0.
- **Next discussion** · How many positions are left for an answer once we count image tiles, the prompt and tags? Phase 1B needs a pinned tokenizer, verified tiling, cleared sources and a bounded CPU protocol before collecting real evidence.

## 2026-12-24 · Phase 1A CPU implementation and fixture review

- Codex implemented [offline preparation](phase1a-example/README.md) from [PR #17](https://github.com/xqzr2000/Russells_SmolOCR/pull/17). The five adapters were exercised with local fictional records. Real upstream packaging and usage rights are open.
- **What went wrong** · One test gave identical pixels conflicting answers. Keeping whichever came first was repeatable only for a particular seed. The pipeline now checks the whole selected sample before writing and sets aside every contradictory copy.
- **What ran** · [125 tests passed](phase1a-example/cpu-review.txt), including 46 data tests. One optional connector test skipped without Torch. Ruff passed. The demo accepted three of five lines, rejected a duplicate and a blank, and wrote two paired shards. Reversing the records preserved every byte. A separate copy verified all 12 checksums.
- **What to discuss** · [Why a ticket needs several hashes](../notebooks/README.md#following-one-ticket-through-the-data-pipeline), which duplicate decisions need visual review and why character counts cannot price a token-based training run.
- **Next** · Russell reviews the code. The next Colab step is a CPU fixture replay, then a separately approved Phase 1B plan and pilot. Complete benchmark image coverage, real token lengths and storage costs remain unknown. No external data, Drive, model, GPU, Colab or Modal usage in this implementation. USD 0 paid compute.

## 2026-12-24 · Phase 1A CPU data plan and long-lived staging decision

- **Decided:** Phase 1A CPU data engineering is next; no separate educational-review milestone. We will improve the results and notebook explanations collaboratively during real milestones. The current recruiter-facing `README.md` tells Russell's story and should be preserved; only progress claims may be updated without an explicit request.
- **Resource policy:** CPU fixtures/code first; Colab A100-40GB is preferred for later approved training pilots, but L4 is a realistic allocation. L4 is not automatically equivalent to A100; a narrower, separately authorized probe may be possible.
- **Storage policy:** after rights and explicit approval, prepare reusable, versioned and hashed dataset shards on Colab CPU/local disk, then **cache approved bundled shards on Google Drive** to avoid repeating work during H100 rental. Train from staged local/approved Modal-accessible storage, not from a live mounted Drive folder.
- **This PR:** plan/handoff/license ledger and standing-rule updates only. No code, dataset download, Drive folder/upload, Colab job or Modal spend.
- **Next owner:** Codex implements CPU `src/smolocr/data/` and tests in a separate PR following [the current full handoff](../agent-handoff/HANDOFF.md) and [Phase 1A contract](PHASE_1A_DATA_ENGINEERING.md). Russell reviews before Phase 1B execution.

## 2026-12-24 · README rewritten around the ability to see

- **Ran:** nothing on Colab or Modal.
- **Why:** the recruiter version from earlier today was easy to scan, but it read like a text project and had lost my reason for starting.
- **Done:** the README now opens on giving SmolLM2 eyes, with an animated example of the goal, and tells how the Mario Ops experiments led here. Claude drafted it from my answers.
- **Decided:** the team is always "Russell working with a team of agents", never "Russell and AI". The rule is in the [writing convention](WRITING_CONVENTIONS.md).
- **Next:** Phase 1 data work, unchanged.

## 2026-12-24 · Phase 0 acceptance and recruiter reading path

- **Decided with Russell:** accept Phase 0A and the Phase 0B **initial feasibility** evidence, explicitly recording the Colab L4 substitution and treating strict wrapper removal as a separate diagnostic, not a change to the original results. A100 validation, larger-sample benchmarking and CDM remain unverified.
- **Done in this documentation PR:** restructure the main README into a recruiter-oriented reading path; add a results/discoveries index; replace the unexecuted educational companion notebook with a conceptual, illustrated notebook-folder README; retain the three executed Phase 0B notebooks, audits and hashes unchanged.
- **Clarified:** the proposed image → SigLIP2 → 2×2 merge → MLP → SmolLM2 flow is a design, not a trained model; the SVG highlights conceptual order, not actual execution timings.
- **Next:** review/merge this documentation PR, then draft the Phase 1 CPU data/permissions work. No new GPU or download authorization is implied.

## 2026-12-24 · Phase 0B external baselines

- Russell ran the Colab agent’s CPU and L4 notebooks. Codex verified all 26 artifact checksums and replayed the [four reports](../results/phase0b/README.md) on CPU.
- A conversion failure tells us where scoring stopped. Qwen returned fenced HTML. SmolDocling appended a turn marker after its OTSL region. Removing complete wrappers let the same evaluator score 30 of 34 tables. One incomplete region, ragged rows, an empty full cell and text outside cells still failed.
- Conversion alone says little about content. On one table, both models converted and scored below 0.33 TEDS. Record coverage and score together. Keep the five full-page attempts separate until regions can be matched.
- PaddleOCR-VL-1.6 had the highest table similarity on this small set. Formula scores use cleaned-LaTeX edit distance. The L4 measurements leave A100 performance open. Modal spend remains USD 0.

## 2026-12-24 · Phase 0A CPU evaluation harness

- Russell approved the v1.5 annotation JSON alone. Codex built the [CPU evaluator](PHASE_0A_EVALUATION.md) and [50-crop manifest](../results/phase0a-50.json) from the merged [PR #11](https://github.com/xqzr2000/Russells_SmolOCR/pull/11) base. No GPU use or Modal spend.
- The dataset's default revision has advanced. On the pinned release, `text_english` differs from the card's `text_en`. Two English table references failed parsing before selection. Codex fixed 17 text, 17 table and 16 formula IDs across 48 pages, using seed 0.
- Bare OTSL yielded no tables through Docling's document loader. Wrapped, validated OTSL worked. A changed letter reduces TEDS while TEDS-S stays perfect when the rows and spans match.
- Codex ran `uv sync --group dev`, `uv run pytest` (58 passed, one optional Torch module skipped), and `uv run ruff check .` (passed). The release self-check passed 50 reference replays and 17 single-cell perturbations. Model quality remains unknown.
- Russell reviews the implementation. Phase 0B needs separate download and A100 approval, real page verification and raw predictions. The [current handoff](../agent-handoff/HANDOFF.md) records the open gates.

## 2026-12-21 · Learning goal: how a VLM reads an image

- **Ran:** nothing on Modal.
- **Question:** I assumed a VLM's vision model writes a text description and the LLM reasons over that text. It doesn't, so I wanted to know how an image becomes tokens, what happens to position embedding, and whether it is one pipeline or two.
- **Found:** patches become vectors, never token IDs. The connector brings them to SmolLM2's 2,048 width and they overwrite `<|image|>` placeholders in the input. Position is added twice: a learned 2D grid inside SigLIP2, then ordinary 1D RoPE positions in the LLM, the same as text. PaddleOCR-VL gives its LLM 3D-RoPE instead. One forward pass, no text in the middle.
- **Done:** study notes in [how-a-vlm-reads-an-image.md](how-a-vlm-reads-an-image.md); `image_layout` and `sequence_length` in `smolocr.model.tokens`, with tests; the original proposed companion exercise; the material is now incorporated into the [notebook-folder learning guide](../notebooks/README.md#2-how-our-proposed-model-would-read-an-image).
- **Next:** three cheap checks on the Phase 2 checkpoint (shape check, shuffled vectors, tile tags), listed at the end of the notes. Phase 0, unchanged.

## 2026-12-20 · README aligned with Track 3's completion

- **Ran:** nothing on Modal for SmolOCR.
- **Done:** CS336 Track 3 was restarted on Dec 19 under its own USD 300 limit and finished on Dec 20. A 1.38B model reached DCLM CORE 0.2584 against GPT-2 XL's 0.2565, and SFT and DPO chat models were released on Hugging Face, for USD 156.10. The README's track table and the Track 3 section now say so, in place of "paused, and the money goes here instead."
- **Decided:** SmolOCR's plan is unchanged: SmolLM2-1.7B as the backbone, USD 350 budget kept separate. My own 1.38B model saw 6.93B tokens against SmolLM2's 11T, so the confound argument for a strong pretrained backbone still holds.
- **Corrected:** Track 3 now covers multi-GPU training, Muon and CORE, and its chat SFT was token-level SFT on short replies. What's new for SFT here is long, structured, image-conditioned output.
- **Next:** Phase 0, unchanged.

## 2026-12-07 · README aligned with the completed CS336 repository

- **Ran:** nothing on Modal yet.
- **Done:** the CS336 repository is complete at its current scope (its PR #21). The README now includes its last experiment, SST-5 fine-tuning (52.2% test accuracy with full fine-tuning, level with GPT-2 124M; released classifier 51.58%), and links to its Track 3 section, plan and learning log.
- **Decided:** Track 3 stays paused. A GPT-2 XL-level run is affordable for what it reaches (USD 180–290 planned, against about USD 43,000 to train GPT-2 in 2019), but the money goes to SmolOCR, because a VLM teaches me more per dollar and needs a strong pretrained backbone.
- **Corrected:** SmolOCR is not my first supervised fine-tuning; SST-5 already did full-parameter fine-tuning of a classifier. What's new here is fine-tuning a model to generate long structured output.
- **Next:** Phase 0, unchanged.

## 2026-12-05 · Repository set up

- **Ran:** nothing on Modal yet.
- **Done:** repo created with the README, plan docs, Python package skeleton, Modal app stubs and configs.
- **Decided:** budget raised from USD 300 to USD 350 to keep the full Stage 2 (2.8M sample-passes) and the SmolLM2-360M ablation. Modal's H100 is USD 4.29/h, not the USD 3.95 in the handoff, so the plan was re-costed (see training-cost.md).
- **Next:** Phase 0. OmniDocBench crop list, OTSL/DocTags → HTML converter, four baselines on 50 crops.
