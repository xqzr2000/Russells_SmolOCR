# Training cost: plan vs actual

Budget plan v1, Dec 5, 2026. Total budget **USD 350** (raised from USD 300 on Dec 5, 2026 to keep the full recipe: Stage 2 at 2.8M sample-passes plus the SmolLM2-360M ablation).

All hours are estimates from FLOP counts until Phase 2 measures real throughput. When it does, every line below is recomputed and the old estimate kept beside it.

## Phase 0B observations · December 24, 2026

**Modal H100 spend remains USD 0 of USD 350.** Russell used a Colab L4 for [external inference](../results/phase0b/README.md). At the reported 2.73 CU/hour, the four retained runs plus page probe took 2,610.11 seconds (about 1.979 CU). A separate 834.79-second PaddleOCR-VL run adds about 0.633 CU. The combined estimate of 2.612 CU excludes setup, downloads and idle time. The final Colab charge is unknown. These observations do not establish H100 cost or A100 throughput.

## Planning rate

USD 4.75 per H100-hour: USD 4.29 for the GPU plus about USD 0.45 for CPU and memory. Prices from [Modal's pricing page](https://modal.com/pricing), early December 2026.

| Item | Modal price | Per hour |
| --- | --- | --- |
| H100 | USD 0.001192 / s | USD 4.29 |
| H200 (141 GB) | USD 0.001386 / s | USD 4.99 |
| B200 | USD 0.002081 / s | USD 7.49 |
| CPU | USD 0.0000131 / physical core / s | USD 0.047 per core |
| Memory | USD 0.00000222 / GiB / s | USD 0.008 per GiB |
| Starter plan | USD 0 a month | USD 30 free credits each month |

- **Container size (guess):** 4 physical cores and 32 GiB with each H100. Phase 2 sets the real size.
- **Do not pin a region.** Region selection multiplies every price by 1.15 to 1.75.
- **GPU functions are always preemptible.** Checkpoint every 30 minutes; a preemption then loses at most about USD 2.40 of work.
- **Free credits** are not counted in the plan; they are extra margin.

## Lines

| Line | H100-hours (est.) | Base cost (USD) | Planned line (USD) | Actual (USD) |
| --- | --- | --- | --- | --- |
| Phase 2 smoke test and throughput runs | 3 | 14 | 15 | |
| Data prep (CPU only) | 0 | 6 | 10 | |
| Stage 1: 1M lines, projector only | 2.6 | 12 | 15 | |
| Stage 2: 2.8M sample-passes | 32 | 152 | 180 | |
| Ablation: SmolLM2-360M, Stage 1 + Stage 2 | 12.3 | 58 | 65 | |
| Evaluation: about 10 model runs on 3,000 crops | 4 | 19 | 20 | |
| Reserve, used only after results exist | | | 45 | |
| **Total** | **about 54** | **261** | **350** | |

## How the hours are estimated

6ND rule, at 30% of the H100's bf16 peak (3e14 useful FLOP/s) for the 1.7B model and 20% for the 360M ablation:

$$\text{FLOPs per sample} \approx 6\,(0.4\text{B} \cdot \text{patches} + N_{\text{LLM}} \cdot \text{tokens})$$

| Sample type | Tiles | LLM tokens (visual + text) | FLOPs per sample, 1.7B |
| --- | --- | --- | --- |
| Stage 1 short line (frozen: encoder forward only, LLM 4ND) | 1 | about 290 | 2.8e12 |
| Synthetic text block | about 1.5 | about 630 | 10.2e12 |
| olmOCR page, up to 6 tiles + global | 7 | about 3,000 | 48e12 |
| PubTabNet table | about 1.3 | about 930 | 12.8e12 |
| UniMER formula | 1 | about 320 | 5.7e12 |

Tiles and token counts per type are guesses; Phase 1 measures them from the real shards.

## Spending rules

- Every training function takes a hard `max_samples` and a timeout, set in code before launch (`smolocr.train.budget`).
- Phase 2 gate: measured cost at most USD 55 per 1M samples.
- If Stage 2 runs over its line, pull a lever rather than spend the reserve:
  1. Cap olmOCR pages at 4 tiles and run them once (saves about USD 25). Pages are 28% of Stage 2's compute for 7% of its samples.
  2. Run synthetic text blocks once (saves about USD 22).
  3. Scale Stage 2 to about 2.2M passes.
- **Pessimistic case:** at 20% of peak, Stage 1 costs about USD 18 and Stage 2 about USD 228. nanoVLM-222M's published run works out to only about 3% of peak, though a 1.7B model wastes less time on overhead.
- **Optional Phase 2 check:** an H200 costs 16% more per hour but may remove gradient checkpointing. One 20-minute timing run on each settles it for about USD 3.

## Open questions

- [ ] Modal plan: Starter (no environment budgets) or Team (USD 250 a month)? This plan assumes Starter.
- [ ] Do Modal's free credits count toward the USD 350, or stay as extra margin? This plan keeps them as margin.
- [ ] Does the Starter plan have any workspace-wide spending limit?
- [ ] Modal's maximum function timeout (24 hours, from memory), so long runs are chained with resume.
- [ ] Is Modal Volume storage billed, for about 200 to 300 GB of parquet shards?

## Spend log

| Date | Run | GPU | Duration | Cost (USD) | Running total (USD) |
| --- | --- | --- | --- | --- | --- |
| | | | | | 0 |
