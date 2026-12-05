from pathlib import Path

from smolocr.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_stage2_merges_model_config():
    cfg = load_config(ROOT / "configs/stage2.yaml")
    assert cfg["model"]["language_model"] == "HuggingFaceTB/SmolLM2-1.7B"
    assert cfg["max_samples"] == 2_800_000
    assert sum(cfg["data"].values()) * cfg["epochs"] == cfg["max_samples"]


def test_ablation_overrides_language_model():
    cfg = load_config(ROOT / "configs/ablation_360m.yaml")
    assert cfg["model"]["language_model"] == "HuggingFaceTB/SmolLM2-360M"
    assert cfg["model"]["lm_hidden"] == 960


def test_budget_lines_sum_to_plan():
    lines = [
        load_config(ROOT / f"configs/{n}.yaml")["budget_usd"]
        for n in ("smoke", "stage1", "stage2", "ablation_360m", "eval")
    ]
    # 15 + 15 + 180 + 65 + 20 = 295; data prep (10) and reserve (45) bring it to 350.
    assert sum(lines) + 10 + 45 == 350
