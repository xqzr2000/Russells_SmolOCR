"""Batch accepted examples and align next-token cross entropy exactly once."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from smolocr.preprocessing import Policy
from smolocr.preprocessing.sequence import IGNORE, IMAGE_ID, Example


@dataclass
class Batch:
    input_ids: torch.Tensor
    labels: torch.Tensor | None
    attention_mask: torch.Tensor

    def to(self, device):
        labels = None if self.labels is None else self.labels.to(device)
        return Batch(self.input_ids.to(device), labels, self.attention_mask.to(device))


def collate(examples: list[Example], policy: Policy) -> Batch:
    if not examples:
        raise ValueError("empty batch")
    for example in examples:
        if (
            example.audit["reason"] is not None
            or example.audit["policy_sha256"] != policy.fingerprint
            or not 0 < len(example.input_ids) <= policy.model["max_seq_len"]
            or len(example.input_ids) != len(example.labels)
        ):
            raise ValueError("rejected or incompatible example")
    width = max(len(e.input_ids) for e in examples)
    # PAD and EOS share ID 0. Only lengths determine the mask.
    ids = torch.zeros((len(examples), width), dtype=torch.long)
    labels = torch.full_like(ids, IGNORE)
    attention = torch.zeros_like(ids)
    for i, example in enumerate(examples):
        n = len(example.input_ids)
        region = slice(width - n, width) if policy.padding_side == "left" else slice(0, n)
        ids[i, region] = torch.tensor(example.input_ids)
        labels[i, region] = torch.tensor(example.labels)
        attention[i, region] = 1
    return Batch(ids, labels, attention)


def insert_visual(batch: Batch, embeddings, projected, policy: Policy, *, width=None):
    """One [tiles, positions, width] tensor per example. Never spill into a neighbor."""
    if (
        len(projected) != len(batch.input_ids)
        or embeddings.shape != (*batch.input_ids.shape, width or policy.model["lm_hidden"])
    ):
        raise ValueError("wrong batch dimensions")
    result = embeddings.clone()
    for i, vectors in enumerate(projected):
        mask = batch.input_ids[i] == IMAGE_ID
        if (
            vectors.ndim != 3
            or vectors.shape[1:] != (policy.per_tile, embeddings.shape[-1])
            or vectors.shape[0] * policy.per_tile != int(mask.sum())
        ):
            raise ValueError("projector and placeholder mismatch")
        result[i, mask] = vectors.flatten(0, 1).to(embeddings.dtype)
    return result


def causal_loss(logits, batch: Batch):
    """Raw decoder logits at t predict labels at t+1. Do not shift in the decoder too."""
    labels = batch.labels
    if (
        logits.ndim != 3
        or logits.shape[:2] != labels.shape
        or labels.shape != batch.attention_mask.shape
    ):
        raise ValueError("logits and labels must share batch and time dimensions")
    active = prediction_mask(batch)
    return F.cross_entropy(logits[:, :-1][active].float(), labels[:, 1:][active])


def prediction_mask(batch: Batch):
    labels = batch.labels
    active = labels[:, 1:] != IGNORE
    attended = batch.attention_mask.bool()
    if (
        (labels[:, 0] != IGNORE).any()
        or not active.any(dim=1).all()
        or (active & ~(attended[:, :-1] & attended[:, 1:])).any()
    ):
        raise ValueError("missing supervision or target at padding boundary")
    return active
