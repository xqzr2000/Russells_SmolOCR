"""Assemble unpadded IDs and retain rejected examples for audit, never for batching."""

import re
from dataclasses import dataclass
from itertools import chain

from smolocr.data.schema import Rejected, digest
from smolocr.model.tokens import image_layout
from smolocr.preprocessing import Policy
from smolocr.preprocessing.images import PreparedImage

IGNORE = -100
IMAGE_ID = 49152
MARKERS = {
    "image_token": "<|image|>",
    "global_image_token": "<|global_image|>",
    **{f"r{r}c{c}": f"<row_{r}_col_{c}>" for r in range(1, 9) for c in range(1, 9)},
}


@dataclass(frozen=True)
class Example:
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    audit: dict


class Assembler:
    """Bind the registered base tokenizer once. Caller supplies a verified local instance."""

    def __init__(self, tokenizer, policy: Policy):
        self.tokenizer = tokenizer
        self.policy = policy
        if (
            tokenizer.chat_template is not None
            or (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.unk_token_id) != (0, 0, 0)
            or tokenizer.pad_token_id != 0
            or len(tokenizer) != IMAGE_ID + policy.markers
        ):
            raise ValueError("unexpected tokenizer or special tokens")
        self.markers = {}
        for expected, marker in enumerate(MARKERS.values(), start=IMAGE_ID):
            if self.encode(marker) != (expected,):
                raise ValueError(f"unexpected marker ID for {marker}")
            self.markers[marker] = expected
        self.reserved = set(tokenizer.all_special_ids) | set(self.markers.values())
        self.prefixes = {task: self.encode(s) for task, s in policy.prefixes.items()}

    def encode(self, text):
        return tuple(self.tokenizer.encode(text, add_special_tokens=False, truncation=False))

    def _build_context(self, image: PreparedImage) -> tuple[int, ...]:
        """No reference text or labels, even temporarily."""
        info = image.audit
        task = info["task"]
        if info["policy_sha256"] != self.policy.fingerprint:
            raise ValueError("inconsistent image policy")
        layout = image_layout(*info["resized_wh"], tile=self.policy.model["tile_size"])
        tags = [tag for tag, _ in layout[::2]]
        if (
            tags != info["tags"]
            or len(tags) != len(image.pixels)
            or len(tags) != len(image.rgb)
            or len(tags) != info["emitted"]
        ):
            raise ValueError("inconsistent tile order or count")
        prefix = self.prefixes[task]
        visual = self.markers[MARKERS["image_token"]]
        placeholders = (visual,) * self.policy.per_tile
        image_ids = tuple(chain.from_iterable((self.markers[t], *placeholders) for t in tags))
        context = (self.tokenizer.bos_token_id, *image_ids, *prefix)
        if context.count(visual) != sum(n for _, n in layout[1::2]):
            raise ValueError("image placeholders do not match projected positions")
        return context

    def prompt(self, image: PreparedImage) -> tuple[int, ...]:
        context = self._build_context(image)
        if len(context) >= self.policy.model["max_seq_len"]:
            raise ValueError("no room for generation")
        return context

    def assemble(self, image: PreparedImage, answer: str) -> Example:
        from smolocr.data.validate import validate_target

        context = self._build_context(image)
        info = image.audit
        task = info["task"]
        tags = info["tags"]
        prefix = self.prefixes[task]
        visual = IMAGE_ID
        audit = {
            "task": task, "policy_sha256": self.policy.fingerprint,
            "image_sha256": info["f32_sha256"], "answer": answer,
            "prefix_ids": list(prefix), "positions": None, "reason": None,
        }
        try:
            validate_target(answer, task)
            target = self.encode(answer)
            if not target:
                raise Rejected("empty_target")
            if self.reserved.intersection(target) or re.search(r"<row_\d+_col_\d+>", answer):
                raise Rejected("reserved_marker")
        except Rejected as error:
            return Example((), (), {**audit, "reason": str(error)})

        supervised = (*target, self.tokenizer.eos_token_id)
        ids = context + supervised
        labels = (IGNORE,) * len(context) + supervised
        limit = self.policy.model["max_seq_len"]
        counts = {
            "bos": 1, "tags": len(tags), "placeholders": ids.count(visual),
            "prefix": len(prefix), "answer": len(target), "eos": 1,
        }
        if sum(counts.values()) != len(ids):
            raise ValueError("image placeholders do not match projected positions")
        audit.update(
            positions={
                **counts, "total": len(ids), "limit": limit, "excess": max(0, len(ids) - limit)
            },
            input_sha256=digest(ids), labels_sha256=digest(labels), answer_start=len(context),
            reason="context_overflow" if len(ids) > limit else None,
        )
        return Example(ids, labels, audit)
