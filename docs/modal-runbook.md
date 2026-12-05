# Modal runbook

How runs are set up, stored and resumed on Modal. Fill in the blanks as Phase 0 to 2 verify them.

## One-time setup

1. `uv sync`, then `uv run modal setup` to authenticate.
2. Create the secrets (never commit keys):
   - `modal secret create huggingface HF_TOKEN=...`
   - `modal secret create wandb WANDB_API_KEY=...` (optional)
3. Create the volumes:
   - `modal volume create smolocr-data`: sharded parquet (image bytes + target text).
   - `modal volume create smolocr-ckpt`: checkpoints and run logs.
4. Set a workspace spending limit if the plan offers one (to verify on Starter).

## Rules every run follows

- One H100 per run, **no region pinning** (it multiplies prices by 1.15 to 1.75).
- Every function has a `timeout` and a hard `max_samples` from its config. The budget guard refuses to launch a run whose estimated cost exceeds its line.
- Checkpoint to `smolocr-ckpt` every 30 minutes; GPU functions are preemptible and resume from the latest checkpoint.
- Data prep runs on CPU-only functions, so GPU time is never spent decoding PDFs.
- After every run, add a row to the spend log in [training-cost.md](training-cost.md).

## Entry points

| App | Purpose | GPU |
| --- | --- | --- |
| `modal_apps/data_prep.py` | Render synthetic text; convert olmOCR, PubTabNet, UniMER to parquet shards | none |
| `modal_apps/train.py` | Stage 1, Stage 2, ablation, smoke test (chosen by config) | H100 |
| `modal_apps/eval.py` | Run a model on the OmniDocBench crops and score it | H100 |

## Resume after preemption

Training restarts read `latest.pt` from the run's folder on `smolocr-ckpt`, restoring model, optimizer, scheduler, data-loader position and the sample counter. *To implement and test in Phase 2.*

## To verify

- [ ] Maximum function timeout, and how long runs are chained.
- [ ] Whether Volume storage is billed.
- [ ] Whether Starter has a spending limit.
