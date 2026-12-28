"""Bounded adapter updates over sequences of (PreparedImage, answer) pairs."""

import math
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from smolocr.data.schema import SHA256, digest, sha
from smolocr.model import checkpoint
from smolocr.model.connection import FIRST_TAG


@dataclass(frozen=True)
class Limits:
    max_steps: int
    max_wall_seconds: float
    max_examples: int
    max_seq_len: int
    batch_size: int
    accumulation: int
    seed: int
    max_new_tokens: int
    checkpoint_interval: int
    checkpoint_path: str
    adapter_lr: float = 3e-4
    tag_lr: float = 1e-3
    clip_norm: float = 1.0

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is int and (
                type(value) is not int or value < (0 if field.name == "seed" else 1)
            ):
                raise ValueError(field.name)
            if field.type is float and (
                type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            ):
                raise ValueError(field.name)
        if not isinstance(self.checkpoint_path, str) or not self.checkpoint_path.strip():
            raise ValueError("checkpoint path required")
        if self.seed >= 2**32 or not self.max_new_tokens < self.max_seq_len <= 4096:
            raise ValueError("invalid seed or context limits")


@dataclass(frozen=True)
class Revisions:
    vision: str
    decoder: str
    tokenizer: str
    manifest_sha256: str

    def __post_init__(self):
        if not all(isinstance(v, str) and v.strip() for v in asdict(self).values()):
            raise ValueError("missing revision")
        if not SHA256.fullmatch(self.manifest_sha256):
            raise ValueError("invalid manifest hash")


def _describe(model, data, limit):
    records = []
    for image, answer in data:
        example = model.assembler.assemble(image, answer)
        if example.audit["reason"] or len(example.input_ids) > limit:
            raise ValueError("rejected or oversized example")
        if sha(image.pixels.tobytes()) != image.audit["f32_sha256"]:
            raise ValueError("image hash mismatch")
        records.append(example.audit)
    return digest(records)


class Runner:
    def __init__(self, model, train, validation, limits: Limits, revisions: Revisions):
        self.model = model
        self.train = tuple(train)
        self.validation = tuple(validation)
        self.cfg = limits
        self.path = Path(limits.checkpoint_path)
        model.check_layout()
        self.cuda = model.device.type == "cuda"
        if not self.train or not isinstance(revisions, Revisions):
            raise ValueError("training examples and revisions required")
        self.contract = dict(
            version=1,
            config=asdict(limits),
            revisions=asdict(revisions),
            metadata=model.metadata,
            device=str(model.device),
            vision_dtype=str(model.vision.dtype),
            decoder_dtype=str(model.lm.dtype),
            train=_describe(model, self.train, limits.max_seq_len),
            validation=_describe(model, self.validation, limits.max_seq_len),
        )
        self.adapter = torch.optim.AdamW(model.adapter.parameters(), lr=limits.adapter_lr)
        self.tags = torch.optim.SGD(
            [model.tags.weight], lr=limits.tag_lr, momentum=0, weight_decay=0
        )
        self._check_groups()
        self.step = self.epoch = self.cursor = self.examples = self.tokens = self.tiles = 0
        self.elapsed = 0.0
        self.seen = set()
        self.order = self._order()

    def _check_groups(self):
        (adapter,) = self.adapter.param_groups
        (tags,) = self.tags.param_groups
        if (
            set(adapter["params"]) != set(self.model.adapter.parameters())
            or tags["params"] != [self.model.tags.weight]
            or tags["weight_decay"]
            or tags["momentum"]
            or adapter["lr"] != self.cfg.adapter_lr
            or tags["lr"] != self.cfg.tag_lr
        ):
            raise ValueError("invalid optimizer groups")

    def generate(self, image):
        if len(self.model.assembler.prompt(image)) + self.cfg.max_new_tokens > self.cfg.max_seq_len:
            raise ValueError("configured context overflow")
        return self.model.generate(image, max_new_tokens=self.cfg.max_new_tokens)

    def _order(self):
        order = list(range(len(self.train)))
        random.Random(self.cfg.seed + self.epoch).shuffle(order)
        return order

    def _next(self):
        if self.cursor == len(self.order):
            self.epoch += 1
            self.order = self._order()
            self.cursor = 0
        index = self.order[self.cursor]
        self.cursor += 1
        return self.train[index]

    def _progress(self):
        return dict(
            step=self.step,
            epoch=self.epoch,
            cursor=self.cursor,
            examples=self.examples,
            tokens=self.tokens,
            tiles=self.tiles,
            seen=sorted(self.seen),
            order=self.order,
        )

    def _save(self, elapsed):
        state = dict(
            contract=self.contract,
            progress=self._progress(),
            elapsed=elapsed,
            adapter=self.model.adapter.state_dict(),
            tags=self.model.tags.state_dict(),
            adamw=self.adapter.state_dict(),
            sgd=self.tags.state_dict(),
            rng=checkpoint.rng_state(self.cuda),
            accumulation=0,
        )
        return checkpoint.save(self.path, state)

    def _restore(self):
        state = checkpoint.load(self.path)
        required = {
            "contract",
            "progress",
            "elapsed",
            "adapter",
            "tags",
            "adamw",
            "sgd",
            "rng",
            "accumulation",
        }
        if set(state) != required or set(state["progress"]) != set(self._progress()):
            raise ValueError("incomplete checkpoint")
        if state["contract"] != self.contract or state["accumulation"] != 0:
            raise ValueError("incompatible checkpoint")
        for key in self._progress():
            setattr(self, key, state["progress"][key])
        self.seen = set(self.seen)
        self.elapsed = state["elapsed"]
        if (
            self.order != self._order()
            or not 0 < self.cursor <= len(self.train)
            or self.examples != self.epoch * len(self.train) + self.cursor
            or self.examples != self.step * self.cfg.batch_size * self.cfg.accumulation
            or not 0 < self.step <= self.cfg.max_steps
            or self.examples > self.cfg.max_examples
            or not 0 <= self.elapsed < math.inf
        ):
            raise ValueError("invalid checkpoint progress")
        self.model.adapter.load_state_dict(state["adapter"])
        self.model.tags.load_state_dict(state["tags"])
        self.adapter.load_state_dict(state["adamw"])
        self.tags.load_state_dict(state["sgd"])
        self._check_groups()
        for param in self.model.adapter.parameters():
            slot = self.adapter.state.get(param, {})
            if (
                set(slot) != {"step", "exp_avg", "exp_avg_sq"}
                or slot["step"].item() != self.step
                or any(slot[k].shape != param.shape for k in ("exp_avg", "exp_avg_sq"))
            ):
                raise ValueError("incomplete AdamW state")
        checkpoint.restore_rng(state["rng"])
        return checkpoint.identity(self.path)

    @torch.no_grad()
    def _validate(self, expired):
        if not self.validation:
            return None
        self.model.eval()
        total = tokens = 0
        for image, answer in self.validation:
            if expired():
                return None
            loss, scores = self.model([image], [answer])
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite validation loss")
            total += loss.item() * len(scores)
            tokens += len(scores)
        return total / tokens

    def _update(self, expired):
        self.model.train()
        self.adapter.zero_grad(set_to_none=True)
        self.tags.zero_grad(set_to_none=True)
        rows = set()
        total = tokens = tiles = 0
        for _ in range(self.cfg.accumulation):
            if expired():
                return None
            batch = [self._next() for _ in range(self.cfg.batch_size)]
            images, answers = zip(*batch, strict=True)
            for image in images:
                tiles += len(image.pixels)
                for tag in image.audit["tags"]:
                    rows.add(self.model.assembler.markers[tag] - FIRST_TAG)
            loss, scores = self.model(images, answers)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            count = len(scores)
            (loss * count).backward()
            total += loss.item() * count
            tokens += count
            del loss, scores

        params = [*self.model.adapter.parameters(), self.model.tags.weight]
        for param in params:
            param.grad.div_(tokens)
        torch.nn.utils.clip_grad_norm_(params, self.cfg.clip_norm, error_if_nonfinite=True)
        weight = self.model.tags.weight
        absent = sorted(set(range(len(weight))) - rows)
        before = weight.detach()[absent]
        if weight.grad[absent].any():
            raise RuntimeError("unexpected tag gradient")
        if expired():
            return None
        self.adapter.step()
        self.tags.step()
        if not torch.equal(weight[absent], before):
            raise RuntimeError("inactive tag changed")
        if not all(torch.isfinite(p).all() for p in params):
            raise FloatingPointError("nonfinite update")
        self.seen.update(rows)
        self.step += 1
        self.examples += self.cfg.batch_size * self.cfg.accumulation
        self.tokens += tokens
        self.tiles += tiles
        return total / tokens

    def run(self, *, resume=False, pause_after=None, emit=print):
        """Single invocation per runner. Exceptions are fatal. Resume from disk only."""
        if getattr(self, "_started", False):
            raise RuntimeError("construct a fresh runner")
        if pause_after is not None and (type(pause_after) is not int or pause_after <= 0):
            raise ValueError("positive pause step required")
        self._started = True
        start = monotonic()
        cfg = self.cfg
        device = self.model.device
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(device)
        self._check_groups()
        if resume:
            emit(dict(restored=self._restore()))
        else:
            if self.path.exists():
                raise FileExistsError(self.path)
            random.seed(cfg.seed)
            np.random.seed(cfg.seed)
            torch.manual_seed(cfg.seed)

        def elapsed():
            return self.elapsed + (monotonic() - start)

        def expired():
            return elapsed() >= cfg.max_wall_seconds

        def stop_reason():
            if expired():
                return "max_wall_seconds"
            if self.step >= cfg.max_steps:
                return "max_steps"
            if self.examples + cfg.batch_size * cfg.accumulation > cfg.max_examples:
                return "max_examples"
            if pause_after is not None and self.step >= pause_after:
                return "paused"

        emit(
            dict(
                contract=self.contract,
                gpu=torch.cuda.get_device_name(device) if self.cuda else None,
            )
        )
        reason = stop_reason()
        while not reason:
            position = self.epoch, self.cursor, self.order
            loss = self._update(expired)
            if loss is None:
                self.epoch, self.cursor, self.order = position
                reason = "max_wall_seconds"
                break
            val = self._validate(expired)
            reason = stop_reason()
            record = dict(
                step=self.step,
                examples=self.examples,
                passes=self.examples / len(self.train),
                tokens=self.tokens,
                tiles=self.tiles,
                wall_seconds=elapsed(),
                train_loss=loss,
                validation_loss=val,
                peak_allocated=torch.cuda.max_memory_allocated(device) if self.cuda else None,
                peak_reserved=torch.cuda.max_memory_reserved(device) if self.cuda else None,
            )
            if reason or self.step % cfg.checkpoint_interval == 0:
                record["saved"] = self._save(elapsed())
            emit(record)
            reason = reason or stop_reason()
        result = dict(stop_reason=reason, wall_seconds=elapsed(), **self._progress())
        emit(result)
        return result
