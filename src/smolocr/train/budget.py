"""Cost estimates and the launch guard that keeps every run inside its budget line.

Estimates use the 6ND rule until Phase 2 replaces them with a measured cost per 1M samples.
"""

from __future__ import annotations

from dataclasses import dataclass

H100_PEAK_BF16 = 989e12  # dense FLOP/s
USD_PER_H100_HOUR = 4.75  # USD 4.29 GPU + ~0.45 CPU/memory (planning rate, Dec 2026)


@dataclass(frozen=True)
class SampleShape:
    patches: int  # encoder patches (1,024 per 512 px tile)
    llm_tokens: int  # visual + text tokens seen by the LLM


def flops_per_sample(
    s: SampleShape,
    encoder_params: float = 0.4e9,
    lm_params: float = 1.71e9,
    frozen_backbone: bool = False,
) -> float:
    """Training FLOPs for one sample.

    Full training: 6 * (N_enc * patches + N_lm * tokens).
    Stage 1 (frozen encoder and LLM): encoder forward only (2ND) and LLM forward + input-grad
    backward (about 4ND), since no weight gradients are computed for frozen parts.
    """
    if frozen_backbone:
        return 2 * encoder_params * s.patches + 4 * lm_params * s.llm_tokens
    return 6 * (encoder_params * s.patches + lm_params * s.llm_tokens)


def hours_for(total_flops: float, mfu: float = 0.30) -> float:
    return total_flops / (H100_PEAK_BF16 * mfu) / 3600


def cost_usd(hours: float, rate: float = USD_PER_H100_HOUR) -> float:
    return hours * rate


class BudgetExceeded(RuntimeError):
    pass


def check_launch(estimated_usd: float, line_usd: float, spent_usd: float = 0.0) -> None:
    """Refuse to launch a run whose estimate would push its line over budget."""
    if spent_usd + estimated_usd > line_usd:
        raise BudgetExceeded(
            f"estimate USD {estimated_usd:.2f} + spent USD {spent_usd:.2f} "
            f"exceeds line USD {line_usd:.2f}; scale the run down instead of using the reserve"
        )
